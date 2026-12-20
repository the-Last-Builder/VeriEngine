//! Verified scanner for `CvtRnBf16x2F32` + `StMatrixX4B16` block
//! (`cons_exit_label_pc+1..fence_pc`) of `TmaStoreS2g` epilogue.
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::super::WgStMatrixSite;
use super::helpers::*;
use super::prescan::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::launch::SwizzleKind;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub(super) open spec fn epi_tma_non_st_ok(
    ctx: ScanCtx,
    acc_regs: Seq<RegF32>,
    line: FlatPtxLine,
    pre: WgSymFile,
    post: WgSymFile,
) -> bool {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => (
        dst_r.id as int) < pre.r.len() && exists|k: int|
            #![trigger acc_regs[2 * k]]
            0 <= 2 * k + 1 < acc_regs.len() && acc_regs[2 * k] == lo_f && acc_regs[2 * k + 1]
                == hi_f && post == WgSymFile {
                r: pre.r.update(
                    dst_r.id as int,
                    WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 },
                ),
                ..pre
            },
        FlatPtxLine::Inst { inst } => wg_step_sym_inst(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            pre,
            inst,
            post,
        ),
        _ => false,
    }
}

#[verifier::opaque]
pub(super) open spec fn stmatrix_block_ok(
    ctx: ScanCtx,
    lines: Seq<FlatPtxLine>,
    r_et: (RawWgSkeleton, RawEpiTma),
    acc_sites: (Seq<RegF32>, Seq<WgStMatrixSite>),
    syms: Seq<ExecWgSymFile>,
    cur: WgSymFile,
) -> bool {
    let (r, et) = r_et;
    let (acc_regs, sites) = acc_sites;
    let pc = syms.len() as int;
    &&& sites.len() == ctx.lay.num_acc() / 8
    &&& (forall|a: int, b: int| 0 <= a < b < sites.len() ==> sites[a].pc < sites[b].pc)
    &&& (forall|ch: int|
        0 <= ch < sites.len() ==> {
            let sm = #[trigger] sites[ch];
            &&& (r.cons_exit_label_pc as int) < (sm.pc as int) < pc
            &&& sm.chunk == ch as u32
            &&& (sm.addr_r.id as int) < syms[sm.pc as int].r@.len()
            &&& syms[sm.pc as int].r@[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
                col_off: (32 * ch) as u32,
                swizzle: et.epi_swizzle,
            }
            &&& (forall|j: int|
                0 <= j < 4 ==> (sm.vals[j].id as int) < syms[sm.pc as int].r@.len()
                    && syms[sm.pc as int].r@[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
                    lo_acc: (8 * ch + 2 * j) as u32,
                    hi_acc: (8 * ch + 2 * j + 1) as u32,
                })
            &&& lines[sm.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 {
                    addr_r: sm.addr_r,
                    vals_r4: sm.vals,
                    trans: false,
                },
            })
            &&& (if sm.pc + 1 == pc {
                cur
            } else {
                syms[sm.pc as int + 1]@
            }) == syms[sm.pc as int]@
        })
    &&& (forall|j: int|
        (r.cons_exit_label_pc as int) < j < pc && (forall|ch: int|
            0 <= ch < sites.len() ==> sites[ch].pc as int != j) ==> epi_tma_non_st_ok(
            ctx,
            acc_regs,
            #[trigger] lines[j],
            syms[j]@,
            if j + 1 == pc {
                cur
            } else {
                syms[j + 1]@
            },
        ))
}

fn find_acc_pair(acc_regs: &Vec<RegF32>, lo_f: RegF32, hi_f: RegF32) -> (out: Option<usize>)
    requires
        acc_regs@.len() <= 64,
    ensures
        out is Some ==> {
            let k = out->Some_0 as int;
            0 <= 2 * k + 1 < acc_regs@.len() && acc_regs@[2 * k] == lo_f && acc_regs@[2 * k + 1]
                == hi_f
        },
{
    let n_pairs = acc_regs.len() / 2;
    let mut k: usize = 0;
    while k < n_pairs
        invariant
            0 <= k <= n_pairs == acc_regs@.len() / 2,
            acc_regs@.len() <= 64,
        decreases n_pairs - k,
    {
        if acc_regs[2 * k].id == lo_f.id && acc_regs[2 * k + 1].id == hi_f.id {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn check_stmatrix_line(
    epi_swz: SwizzleKind,
    line: &FlatPtxLine,
    cur: &ExecWgSymFile,
    pc: usize,
    ch: usize,
    num_chunks: usize,
) -> (out: Option<WgStMatrixSite>)
    requires
        num_chunks <= 4,
    ensures
        out is Some ==> {
            let sm = out->Some_0;
            &&& ch < num_chunks && sm.pc == pc && sm.chunk == ch as u32
            &&& (sm.addr_r.id as int) < cur.r@.len()
            &&& cur.r@[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
                col_off: (32 * ch) as u32,
                swizzle: epi_swz,
            }
            &&& (forall|j: int|
                0 <= j < 4 ==> (sm.vals[j].id as int) < cur.r@.len() && cur.r@[sm.vals[j].id as int]
                    == WgSymU32::PackedBf16 {
                    lo_acc: (8 * ch + 2 * j) as u32,
                    hi_acc: (8 * ch + 2 * j + 1) as u32,
                })
            &&& *line == (FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 {
                    addr_r: sm.addr_r,
                    vals_r4: sm.vals,
                    trans: false,
                },
            })
        },
{
    let FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false } } =
        line else {
        return None;
    };
    if ch >= num_chunks {
        return None;
    }
    let want_a = WgSymU32::EpiSwzAddr { col_off: (32 * ch) as u32, swizzle: epi_swz };
    if (addr_r.id as usize) >= cur.r.len() || !sym_u32_eq(cur.r[addr_r.id as usize], want_a) {
        return None;
    }
    let mut j: usize = 0;
    while j < 4
        invariant
            0 <= j <= 4 && ch < num_chunks <= 4,
            forall|m: int|
                0 <= m < j ==> (vals_r4[m].id as int) < cur.r@.len() && cur.r@[vals_r4[m].id as int]
                    == (WgSymU32::PackedBf16 {
                    lo_acc: (8 * ch + 2 * m) as u32,
                    hi_acc: (8 * ch + 2 * m + 1) as u32,
                }),
        decreases 4 - j,
    {
        let v_want = WgSymU32::PackedBf16 {
            lo_acc: (8 * ch + 2 * j) as u32,
            hi_acc: (8 * ch + 2 * j + 1) as u32,
        };
        if (vals_r4[j].id as usize) >= cur.r.len() || !sym_u32_eq(
            cur.r[vals_r4[j].id as usize],
            v_want,
        ) {
            return None;
        }
        j += 1;
    }
    Some(WgStMatrixSite { pc, chunk: ch as u32, addr_r: *addr_r, vals: *vals_r4 })
}

pub(super) fn scan_stmatrix_block(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    acc_regs: &Vec<RegF32>,
) -> (out: Option<(Vec<WgStMatrixSite>, ExecWgSymFile)>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        r.epi_tma is Some,
        r.cons_exit_label_pc < r.epi_tma->Some_0.fence_pc < lines@.len(),
        old(syms)@.len() == r.cons_exit_label_pc as nat + 1,
        exec_sym_dims_wf(ctx, p, old(syms)@[r.cons_exit_label_pc as int]),
        acc_regs@.len() == ctx.lay.num_acc(),
    ensures
        out is Some ==> {
            let (sites, cur) = out->Some_0;
            let et = r.epi_tma->Some_0;
            &&& r.cons_exit_label_pc + 1 < et.fence_pc
            &&& final(syms)@.len() == et.fence_pc as nat
            &&& exec_sym_dims_wf(ctx, p, cur)
            &&& final(syms)@[r.cons_exit_label_pc as int + 1]@ == old(
                syms,
            )@[r.cons_exit_label_pc as int]@
            &&& (forall|k: int|
                0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] final(syms)@[k] == old(
                    syms,
                )@[k])
            &&& (forall|k: int|
                (r.cons_exit_label_pc as int) < k < et.fence_pc as int ==> exec_sym_dims_wf(
                    ctx,
                    p,
                    #[trigger] final(syms)@[k],
                ))
            &&& stmatrix_block_ok(ctx, lines@, (*r, et), (acc_regs@, sites@), final(syms)@, cur@)
        },
{
    let lay = ctx.lay;
    let Some(et) = r.epi_tma else {
        return None;
    };
    let num_chunks = (lay.tile_n / 16) as usize;
    let mut cur = syms[r.cons_exit_label_pc].clone_file();
    let mut stmatrix_sites: Vec<WgStMatrixSite> = Vec::with_capacity(num_chunks);
    let mut pc: usize = r.cons_exit_label_pc + 1;
    while pc < et.fence_pc
        invariant
            scan_ctx_wf(ctx) && ctx.lay == lay,
            r.cons_exit_label_pc + 1 <= pc <= et.fence_pc < lines@.len(),
            syms@.len() == pc && old(syms)@.len() == r.cons_exit_label_pc as nat + 1,
            exec_sym_dims_wf(ctx, p, cur),
            num_chunks as nat == lay.num_acc() / 8 && num_chunks <= 4,
            stmatrix_sites@.len() <= num_chunks && acc_regs@.len() == lay.num_acc(),
            pc == r.cons_exit_label_pc + 1 ==> cur@ == syms@[r.cons_exit_label_pc as int]@,
            pc > r.cons_exit_label_pc + 1 ==> syms@[r.cons_exit_label_pc as int + 1]@
                == syms@[r.cons_exit_label_pc as int]@,
            forall|k: int|
                0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] syms@[k] == old(syms)@[k],
            forall|k: int|
                (r.cons_exit_label_pc as int) < k < pc ==> exec_sym_dims_wf(
                    ctx,
                    p,
                    #[trigger] syms@[k],
                ),
            forall|a: int, b: int|
                0 <= a < b < stmatrix_sites@.len() ==> stmatrix_sites@[a].pc
                    < stmatrix_sites@[b].pc,
            forall|ch: int|
                0 <= ch < stmatrix_sites@.len() ==> {
                    let sm = #[trigger] stmatrix_sites@[ch];
                    &&& (r.cons_exit_label_pc as int) < (sm.pc as int) < pc
                    &&& sm.chunk == ch as u32
                    &&& (sm.addr_r.id as int) < syms@[sm.pc as int].r@.len()
                    &&& syms@[sm.pc as int].r@[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
                        col_off: (32 * ch) as u32,
                        swizzle: et.epi_swizzle,
                    }
                    &&& (forall|j: int|
                        0 <= j < 4 ==> (sm.vals[j].id as int) < syms@[sm.pc as int].r@.len()
                            && syms@[sm.pc as int].r@[sm.vals[j].id as int]
                            == WgSymU32::PackedBf16 {
                            lo_acc: (8 * ch + 2 * j) as u32,
                            hi_acc: (8 * ch + 2 * j + 1) as u32,
                        })
                    &&& lines@[sm.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StMatrixX4B16 {
                            addr_r: sm.addr_r,
                            vals_r4: sm.vals,
                            trans: false,
                        },
                    })
                    &&& (if sm.pc + 1 == pc {
                        cur@
                    } else {
                        syms@[sm.pc as int + 1]@
                    }) == syms@[sm.pc as int]@
                },
            forall|j: int|
                (r.cons_exit_label_pc as int) < j < pc && (forall|ch: int|
                    0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as int != j)
                    ==> epi_tma_non_st_ok(
                    ctx,
                    acc_regs@,
                    #[trigger] lines@[j],
                    syms@[j]@,
                    if j + 1 == pc {
                        cur@
                    } else {
                        syms@[j + 1]@
                    },
                ),
        decreases et.fence_pc - pc,
    {
        let ghost (old_sm, old_pc) = (stmatrix_sites@, pc as int);
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } }) {
            let sm = check_stmatrix_line(
                et.epi_swizzle,
                &lines[pc],
                &cur,
                pc,
                stmatrix_sites.len(),
                num_chunks,
            )?;
            stmatrix_sites.push(sm);
            syms.push(cur.clone_file());
            proof {
                let last_idx = stmatrix_sites@.len() - 1;
                assert(stmatrix_sites@[last_idx].pc as int == old_pc);
                assert forall|j: int|
                    (r.cons_exit_label_pc as int) < j < old_pc + 1 && (forall|ch: int|
                        0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as int
                            != j) implies epi_tma_non_st_ok(
                    ctx,
                    acc_regs@,
                    #[trigger] lines@[j],
                    syms@[j]@,
                    if j + 1 == old_pc + 1 {
                        cur@
                    } else {
                        syms@[j + 1]@
                    },
                ) by {
                    if j == old_pc {
                        assert(stmatrix_sites@[last_idx].pc as int == j);
                    } else {
                        assert forall|ch: int| 0 <= ch < old_sm.len() implies old_sm[ch].pc as int
                            != j by {
                            assert(stmatrix_sites@[ch] == old_sm[ch]);
                        };
                    }
                };
            }
        } else if let FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } =
            &lines[pc] {
            if (dst_r.id as usize) >= cur.r.len() {
                return None;
            }
            let k = find_acc_pair(acc_regs, *lo_f, *hi_f)?;
            let packed = WgSymU32::PackedBf16 {
                lo_acc: (2 * k) as u32,
                hi_acc: (2 * k + 1) as u32,
            };
            let mut next = cur.clone_file();
            next.r.set(dst_r.id as usize, packed);
            proof {
                lemma_wf_update_r(lay, ctx.epi_off, cur@, dst_r.id, packed);
                let kw: int = k as int;
                assert(epi_tma_non_st_ok(ctx, acc_regs@, lines@[pc as int], cur@, next@)) by {
                    reveal(epi_tma_non_st_ok);
                    assert(acc_regs@[2 * kw] == *lo_f && acc_regs@[2 * kw + 1] == *hi_f);
                };
            }
            syms.push(cur);
            cur = next;
        } else {
            let next = match &lines[pc] {
                FlatPtxLine::Inst { inst } => exec_step_sym_wf(ctx, p, &cur, inst)?,
                _ => return None,
            };
            proof {
                assert(epi_tma_non_st_ok(ctx, acc_regs@, lines@[pc as int], cur@, next@)) by {
                    reveal(epi_tma_non_st_ok);
                    reveal(sym_step_rel);
                };
            }
            syms.push(cur);
            cur = next;
        }
        pc += 1;
    }
    if stmatrix_sites.len() != num_chunks {
        return None;
    }
    proof {
        assert(r.cons_exit_label_pc < stmatrix_sites@[0].pc && stmatrix_sites@[0].pc < et.fence_pc);
        reveal(stmatrix_block_ok);
    }
    Some((stmatrix_sites, cur))
}

} // verus!
