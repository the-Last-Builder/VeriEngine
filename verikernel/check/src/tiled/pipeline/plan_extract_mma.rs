//! Verified symbolic walkers for the leader producer block (`TmaA`/`TmaB`/`ExpectTx`
//! in any permutation) and the `MmaSync` compute block (`LdMatrixX4B16` + `MmaSyncBf16M16N8K16`).
use super::plan::*;
use super::plan_extract_compute::*;
use super::plan_extract_walk::*;
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use vstd::prelude::*;

verus! {

fn check_tma_coords(
    sym: &SymRegFile,
    coords: &Vec<Reg32>,
    axis: GridAxis,
    tile: u32,
    batch_dim: Option<(GridAxis, crate::tiled::contraction_eval::DimSource)>,
) -> (ok: bool)
    ensures
        ok == match batch_dim {
            None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len() && (
            coords@[1].id as int) < sym.r@.len() && sym.r@[coords@[0].id as int] == SymU32::LoopK
                && sym.r@[coords@[1].id as int] == (SymU32::TileBase { axis, tile }),
            Some((ba, _)) => coords@.len() == 3 && (coords@[0].id as int) < sym.r@.len() && (
            coords@[1].id as int) < sym.r@.len() && (coords@[2].id as int) < sym.r@.len()
                && sym.r@[coords@[0].id as int] == SymU32::LoopK && sym.r@[coords@[1].id as int]
                == (SymU32::TileBase { axis, tile }) && sym.r@[coords@[2].id as int] == SymU32::Cta(
                ba,
            ),
        },
{
    match batch_dim {
        None => coords.len() == 2 && (coords[0].id as usize) < sym.r.len() && (
        coords[1].id as usize) < sym.r.len() && eq_sym_u32(
            sym.r[coords[0].id as usize],
            SymU32::LoopK,
        ) && eq_sym_u32(sym.r[coords[1].id as usize], SymU32::TileBase { axis, tile }),
        Some((ba, _)) => coords.len() == 3 && (coords[0].id as usize) < sym.r.len() && (
        coords[1].id as usize) < sym.r.len() && (coords[2].id as usize) < sym.r.len() && eq_sym_u32(
            sym.r[coords[0].id as usize],
            SymU32::LoopK,
        ) && eq_sym_u32(sym.r[coords[1].id as usize], SymU32::TileBase { axis, tile })
            && eq_sym_u32(sym.r[coords[2].id as usize], SymU32::Cta(ba)),
    }
}

pub open spec fn prod_site_matches(
    rl: RingLayout,
    line: FlatPtxLine,
    sym: SymRegFile,
    op: ProducerOp,
) -> bool {
    match (op, line) {
        (
            ProducerOp::TmaA,
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            },
        ) => map_id == rl.a_map_id && (desc_rd.id as int) < sym.rd@.len()
            && sym.rd@[desc_rd.id as int] == (SymU64::TmaDesc {
            param_id: rl.a_param_id,
            map_id: rl.a_map_id,
        }) && (dst_smem.id as int) < sym.r@.len() && sym.r@[dst_smem.id as int] == (
        SymU32::SmemAddr {
            region: rl.arena_region,
            slot_stride: rl.slot_stride,
            const_off: rl.a_off,
        }) && mbar_target_matches(sym, mbar, rl.full_region, 8, 0) && match rl.batch_dim {
            None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len() && (
            coords@[1].id as int) < sym.r@.len() && sym.r@[coords@[0].id as int] == SymU32::LoopK
                && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                axis: rl.m_axis,
                tile: rl.tile_m,
            }),
            Some((ba, _)) => coords@.len() == 3 && (coords@[0].id as int) < sym.r@.len() && (
            coords@[1].id as int) < sym.r@.len() && (coords@[2].id as int) < sym.r@.len()
                && sym.r@[coords@[0].id as int] == SymU32::LoopK && sym.r@[coords@[1].id as int]
                == (SymU32::TileBase { axis: rl.m_axis, tile: rl.tile_m })
                && sym.r@[coords@[2].id as int] == SymU32::Cta(ba),
        },
        (
            ProducerOp::TmaB,
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            },
        ) => map_id == rl.b_map_id && (desc_rd.id as int) < sym.rd@.len()
            && sym.rd@[desc_rd.id as int] == (SymU64::TmaDesc {
            param_id: rl.b_param_id,
            map_id: rl.b_map_id,
        }) && (dst_smem.id as int) < sym.r@.len() && sym.r@[dst_smem.id as int] == (
        SymU32::SmemAddr {
            region: rl.arena_region,
            slot_stride: rl.slot_stride,
            const_off: rl.b_off,
        }) && mbar_target_matches(sym, mbar, rl.full_region, 8, 0) && match rl.batch_dim {
            None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len() && (
            coords@[1].id as int) < sym.r@.len() && sym.r@[coords@[0].id as int] == SymU32::LoopK
                && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                axis: rl.n_axis,
                tile: rl.tile_n,
            }),
            Some((ba, _)) => coords@.len() == 3 && (coords@[0].id as int) < sym.r@.len() && (
            coords@[1].id as int) < sym.r@.len() && (coords@[2].id as int) < sym.r@.len()
                && sym.r@[coords@[0].id as int] == SymU32::LoopK && sym.r@[coords@[1].id as int]
                == (SymU32::TileBase { axis: rl.n_axis, tile: rl.tile_n })
                && sym.r@[coords@[2].id as int] == SymU32::Cta(ba),
        },
        (
            ProducerOp::ExpectTx,
            FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes } },
        ) => tx_bytes == rl.a_bytes + rl.b_bytes && mbar_target_matches(
            sym,
            target,
            rl.full_region,
            8,
            0,
        ),
        _ => false,
    }
}

/// Walk `(wait_empty_pc + 2 .. prod_join_pc)`, matching `{TmaA, TmaB, ExpectTx}` in any order.
pub(super) fn walk_prod_sites(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_in: SymRegFile,
    start: usize,
    prod_join_pc: usize,
) -> (out: Option<(SymRegFile, [ProducerSite; 3])>)
    requires
        start < prod_join_pc < lines@.len(),
        old(sym_at)@.len() == start,
        sym_dims_ok(cur_in, p),
        (rl.a_bytes as int) + (rl.b_bytes as int) <= 1_048_575,
    ensures
        out is Some ==> {
            let (cur_out, ps) = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == prod_join_pc
            &&& sym_dims_ok(cur_out, p)
            &&& sa[start as int] == cur_in
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < prod_join_pc ==> sym_dims_ok(#[trigger] sa[k], p))
            &&& start <= ps[0].pc && ps[0].pc < ps[1].pc && ps[1].pc < ps[2].pc && ps[2].pc
                < prod_join_pc
            &&& ps[0].op != ps[1].op && ps[0].op != ps[2].op && ps[1].op != ps[2].op
            &&& (forall|i: int|
                0 <= i < 3 ==> {
                    let s_i = #[trigger] ps@[i];
                    &&& prod_site_matches(*rl, lines@[s_i.pc as int], sa[s_i.pc as int], s_i.op)
                    &&& sym_subsumes(
                        sa[s_i.pc as int],
                        if s_i.pc + 1 == prod_join_pc {
                            cur_out
                        } else {
                            sa[(s_i.pc + 1) as int]
                        },
                    )
                })
            &&& (forall|q: int|
                start <= q < prod_join_pc && q != ps[0].pc && q != ps[1].pc && q != ps[2].pc
                    ==> pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    if q + 1 == prod_join_pc {
                        cur_out
                    } else {
                        sa[q + 1]
                    },
                    false,
                ))
        },
{
    let mut cur = cur_in;
    let mut pc = start;
    let mut sites: Vec<ProducerSite> = Vec::new();
    let mut seen_a = false;
    let mut seen_b = false;
    let mut seen_tx = false;
    while pc < prod_join_pc
        invariant
            start <= pc <= prod_join_pc < lines@.len(),
            sym_at@.len() == pc,
            sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            (rl.a_bytes as int) + (rl.b_bytes as int) <= 1_048_575,
            sites@.len() <= 3,
            sites@.len() == (if seen_a {
                1nat
            } else {
                0nat
            }) + (if seen_b {
                1nat
            } else {
                0nat
            }) + (if seen_tx {
                1nat
            } else {
                0nat
            }),
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> sym_dims_ok(#[trigger] sym_at@[k], p),
            forall|i: int, j: int|
                0 <= i < j < sites@.len() ==> (#[trigger] sites@[i]).pc < (#[trigger] sites@[j]).pc
                    && sites@[i].op != sites@[j].op,
            forall|i: int|
                0 <= i < sites@.len() ==> {
                    let s_i = #[trigger] sites@[i];
                    &&& start <= s_i.pc < pc
                    &&& (s_i.op is TmaA ==> seen_a)
                    &&& (s_i.op is TmaB ==> seen_b)
                    &&& (s_i.op is ExpectTx ==> seen_tx)
                    &&& prod_site_matches(
                        *rl,
                        lines@[s_i.pc as int],
                        sym_at@[s_i.pc as int],
                        s_i.op,
                    )
                    &&& sym_subsumes(
                        sym_at@[s_i.pc as int],
                        if s_i.pc + 1 == pc {
                            cur
                        } else {
                            sym_at@[(s_i.pc + 1) as int]
                        },
                    )
                },
            forall|q: int|
                start <= q < pc && !(exists|i: int|
                    0 <= i < sites@.len() && (#[trigger] sites@[i]).pc == q) ==> pure_line_at(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    sym_next_at(sym_at@, cur, pc, q),
                    false,
                ),
        decreases prod_join_pc - pc,
    {
        match &lines[pc] {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } => {
                let op = if *map_id == rl.a_map_id {
                    if seen_a || (desc_rd.id as usize) >= cur.rd.len() || (dst_smem.id as usize)
                        >= cur.r.len() {
                        return None;
                    }
                    if !eq_sym_u64(
                        cur.rd[desc_rd.id as usize],
                        SymU64::TmaDesc { param_id: rl.a_param_id, map_id: rl.a_map_id },
                    ) || !eq_sym_u32(
                        cur.r[dst_smem.id as usize],
                        SymU32::SmemAddr {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            const_off: rl.a_off,
                        },
                    ) || !check_mbar_target_exec(&cur, *mbar, rl.full_region, 8, 0)
                        || !check_tma_coords(&cur, coords, rl.m_axis, rl.tile_m, rl.batch_dim) {
                        return None;
                    }
                    seen_a = true;
                    ProducerOp::TmaA
                } else if *map_id == rl.b_map_id {
                    if seen_b || (desc_rd.id as usize) >= cur.rd.len() || (dst_smem.id as usize)
                        >= cur.r.len() {
                        return None;
                    }
                    if !eq_sym_u64(
                        cur.rd[desc_rd.id as usize],
                        SymU64::TmaDesc { param_id: rl.b_param_id, map_id: rl.b_map_id },
                    ) || !eq_sym_u32(
                        cur.r[dst_smem.id as usize],
                        SymU32::SmemAddr {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            const_off: rl.b_off,
                        },
                    ) || !check_mbar_target_exec(&cur, *mbar, rl.full_region, 8, 0)
                        || !check_tma_coords(&cur, coords, rl.n_axis, rl.tile_n, rl.batch_dim) {
                        return None;
                    }
                    seen_b = true;
                    ProducerOp::TmaB
                } else {
                    return None;
                };
                let ghost old_sa = sym_at@;
                let ghost old_cur = cur;
                let ghost old_sites = sites@;
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                sites.push(ProducerSite { pc, op });
                proof {
                    let idx = (sites@.len() - 1) as int;
                    assert(sites@[idx].pc == pc);
                    assert forall|q: int|
                        start <= q < pc + 1 && !(exists|i: int|
                            0 <= i < sites@.len() && (#[trigger] sites@[i]).pc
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
                            0 <= i < old_sites.len() && (#[trigger] old_sites[i]).pc == q)) by {
                            if exists|i: int| 0 <= i < old_sites.len() && old_sites[i].pc == q {
                                let i = choose|i: int|
                                    0 <= i < old_sites.len() && old_sites[i].pc == q;
                                assert(sites@[i].pc == q);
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
            FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes } } => {
                if seen_tx || *tx_bytes != rl.a_bytes + rl.b_bytes || !check_mbar_target_exec(
                    &cur,
                    *target,
                    rl.full_region,
                    8,
                    0,
                ) {
                    return None;
                }
                seen_tx = true;
                let ghost old_sa = sym_at@;
                let ghost old_cur = cur;
                let ghost old_sites = sites@;
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                sites.push(ProducerSite { pc, op: ProducerOp::ExpectTx });
                proof {
                    let idx = (sites@.len() - 1) as int;
                    assert(sites@[idx].pc == pc);
                    assert forall|q: int|
                        start <= q < pc + 1 && !(exists|i: int|
                            0 <= i < sites@.len() && (#[trigger] sites@[i]).pc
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
                            0 <= i < old_sites.len() && (#[trigger] old_sites[i]).pc == q)) by {
                            if exists|i: int| 0 <= i < old_sites.len() && old_sites[i].pc == q {
                                let i = choose|i: int|
                                    0 <= i < old_sites.len() && old_sites[i].pc == q;
                                assert(sites@[i].pc == q);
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
            _ => {
                let next = step_pure_line_exec(&cur, &lines[pc], l, env, false)?;
                sym_at.push(cur);
                cur = next;
                pc += 1;
            },
        }
    }
    if sites.len() != 3 {
        return None;
    }
    proof {
        assert forall|q: int|
            start <= q < prod_join_pc && q != sites@[0].pc && q != sites@[1].pc && q
                != sites@[2].pc implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            if q + 1 == prod_join_pc {
                cur
            } else {
                sym_at@[q + 1]
            },
            false,
        ) by {
            assert(!(exists|i: int| 0 <= i < sites@.len() && (#[trigger] sites@[i]).pc == q));
            assert(sym_next_at(sym_at@, cur, prod_join_pc, q) == if q + 1 == prod_join_pc {
                cur
            } else {
                sym_at@[q + 1]
            });
        }
    }
    Some((cur, [sites[0], sites[1], sites[2]]))
}

#[verifier::opaque]
spec fn walk_mma_inv(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    acc_regs: Seq<RegF32>,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    cur: SymRegFile,
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
    next_ks: Seq<u32>,
    start: usize,
    pc: usize,
) -> bool {
    let row_kind_b = if n_panels == 1 {
        LocalMatRow::Lane8
    } else {
        LocalMatRow::Lane16
    };
    let b_panels: nat = if n_panels == 1 {
        1nat
    } else {
        (n_panels / 2) as nat
    };
    &&& mma_loads_sorted(loads)
    &&& mma_loads_steps_disjoint(loads, steps)
    &&& mma_steps_sorted(steps)
    &&& mma_steps_ks_ordered(steps)
    &&& (forall|i: int|
        0 <= i < loads.len() ==> {
            let ld = #[trigger] loads[i];
            let sym = sym_at[ld.pc as int];
            let next_sym = sym_next_at(sym_at, cur, pc, ld.pc as int);
            let off_base = if ld.is_a {
                rl.a_off
            } else {
                rl.b_off
            };
            let sw = if ld.is_a {
                rl.swizzle_a
            } else {
                rl.swizzle_b
            };
            let rk = if ld.is_a {
                LocalMatRow::Lane16
            } else {
                row_kind_b
            };
            &&& start <= ld.pc < pc
            &&& (if ld.is_a {
                (ld.panel as nat) < m_panels as nat
            } else {
                (ld.panel as nat) < b_panels
            })
            &&& (ld.ks as nat) < k_steps as nat
            &&& ld.dst_r4[0].id != ld.dst_r4[1].id && ld.dst_r4[0].id != ld.dst_r4[2].id
                && ld.dst_r4[0].id != ld.dst_r4[3].id && ld.dst_r4[1].id != ld.dst_r4[2].id
                && ld.dst_r4[1].id != ld.dst_r4[3].id && ld.dst_r4[2].id != ld.dst_r4[3].id
            &&& (forall|j: int| 0 <= j < 4 ==> (ld.dst_r4[j].id as int) < sym.r@.len())
            &&& (ld.addr_r.id as int) < sym.r@.len()
            &&& sym.r@[ld.addr_r.id as int] == (SymU32::SmemSwzAddr {
                region: rl.arena_region,
                slot_stride: rl.slot_stride,
                tile_off: (off_base as int + (ld.panel as int) * 32 * (rl.tile_k as int)) as u32,
                row_kind: rk,
                row_bytes: (2 * (rl.tile_k as int)) as u32,
                col_off: (32 * (ld.ks as int)) as u32,
                swizzle: sw,
            })
            &&& lines[ld.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 {
                    dst_r4: ld.dst_r4,
                    addr_r: ld.addr_r,
                    trans: false,
                },
            })
            &&& next_sym.r@.len() == sym.r@.len()
            &&& next_sym.rd@ == sym.rd@ && next_sym.p@ == sym.p@ && next_sym.f@ == sym.f@
            &&& (forall|r: int|
                0 <= r < sym.r@.len() ==> #[trigger] ldmatrix_r_slot_ok(
                    sym,
                    next_sym,
                    ld.dst_r4,
                    r,
                ))
        })
    &&& (forall|i: int|
        0 <= i < steps.len() ==> {
            let st = #[trigger] steps[i];
            let a_ld = loads[st.a_load_idx as int];
            let b_ld = loads[st.b_load_idx as int];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let b_r2 = if st.b_half == 0 {
                [b_ld.dst_r4[0], b_ld.dst_r4[2]]
            } else {
                [b_ld.dst_r4[1], b_ld.dst_r4[3]]
            };
            &&& start <= st.pc < pc
            &&& (st.mp as nat) < m_panels as nat && (st.np as nat) < n_panels as nat
            &&& (st.ks as nat) < k_steps as nat
            &&& (st.ks as int) < next_ks[((st.mp as int) * (n_panels as int) + (
            st.np as int))] as int
            &&& (st.a_load_idx as int) < loads.len()
            &&& (st.b_load_idx as int) < loads.len()
            &&& a_ld.is_a && a_ld.panel == st.mp && a_ld.ks == st.ks
            &&& !b_ld.is_a && b_ld.ks == st.ks
            &&& (if n_panels == 1 {
                b_ld.panel == 0 && st.b_half == 0
            } else {
                b_ld.panel == st.np / 2 && st.b_half == st.np % 2
            })
            &&& a_ld.pc < st.pc && b_ld.pc < st.pc
            &&& mma_step_regs_live(lines, a_ld, b_ld, st)
            &&& f_slots_exact_acc(sym_at[st.pc as int], acc_regs)
            &&& sym_subsumes(sym_at[st.pc as int], sym_next_at(sym_at, cur, pc, st.pc as int))
            &&& match lines[st.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2: mb_r2, c_f4 },
                } => d_f4@ == seq![
                    acc_regs[acc_base],
                    acc_regs[acc_base + 1],
                    acc_regs[acc_base + 2],
                    acc_regs[acc_base + 3],
                ] && c_f4@ == d_f4@ && a_r4@ == a_ld.dst_r4@ && mb_r2@ == b_r2@,
                _ => false,
            }
        })
    &&& (forall|mp: int, np: int, ks: int|
        0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks < next_ks[mp * (
        n_panels as int) + np] as int ==> #[trigger] has_mma_step(
            steps,
            mp as u32,
            np as u32,
            ks as u32,
        ))
    &&& (forall|q: int|
        start <= q < pc && !(exists|i: int| 0 <= i < loads.len() && (#[trigger] loads[i]).pc == q)
            && !(exists|i: int| 0 <= i < steps.len() && (#[trigger] steps[i]).pc == q)
            ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_next_at(sym_at, cur, pc, q),
            false,
        ))
}

proof fn lemma_walk_mma_step_load(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    acc_regs: Seq<RegF32>,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    lines: Seq<FlatPtxLine>,
    old_sa: Seq<SymRegFile>,
    cur: SymRegFile,
    next: SymRegFile,
    old_loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
    next_ks: Seq<u32>,
    start: usize,
    pc: usize,
    item: MmaLoadSite,
)
    requires
        start <= pc < lines.len(),
        (pc as int) < usize::MAX as int,
        old_sa.len() == pc,
        walk_mma_inv(
            l,
            env,
            rl,
            acc_regs,
            m_panels,
            n_panels,
            k_steps,
            lines,
            old_sa,
            cur,
            old_loads,
            steps,
            next_ks,
            start,
            pc,
        ),
        item.pc == pc && (item.ks as nat) < k_steps as nat,
        if item.is_a {
            (item.panel as nat) < m_panels as nat
        } else {
            (item.panel as nat) < (if n_panels == 1 {
                1nat
            } else {
                (n_panels / 2) as nat
            })
        },
        item.dst_r4[0].id != item.dst_r4[1].id && item.dst_r4[0].id != item.dst_r4[2].id
            && item.dst_r4[0].id != item.dst_r4[3].id && item.dst_r4[1].id != item.dst_r4[2].id
            && item.dst_r4[1].id != item.dst_r4[3].id && item.dst_r4[2].id != item.dst_r4[3].id,
        forall|j: int| 0 <= j < 4 ==> (item.dst_r4[j].id as int) < cur.r@.len(),
        (item.addr_r.id as int) < cur.r@.len(),
        cur.r@[item.addr_r.id as int] == (SymU32::SmemSwzAddr {
            region: rl.arena_region,
            slot_stride: rl.slot_stride,
            tile_off: ((if item.is_a {
                rl.a_off
            } else {
                rl.b_off
            }) as int + (item.panel as int) * 32 * (rl.tile_k as int)) as u32,
            row_kind: if item.is_a {
                LocalMatRow::Lane16
            } else if n_panels == 1 {
                LocalMatRow::Lane8
            } else {
                LocalMatRow::Lane16
            },
            row_bytes: (2 * (rl.tile_k as int)) as u32,
            col_off: (32 * (item.ks as int)) as u32,
            swizzle: if item.is_a {
                rl.swizzle_a
            } else {
                rl.swizzle_b
            },
        }),
        lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 {
                dst_r4: item.dst_r4,
                addr_r: item.addr_r,
                trans: false,
            },
        }),
        next.r@.len() == cur.r@.len() && next.rd@ == cur.rd@ && next.p@ == cur.p@ && next.f@
            == cur.f@,
        forall|r: int|
            0 <= r < cur.r@.len() ==> #[trigger] ldmatrix_r_slot_ok(cur, next, item.dst_r4, r),
    ensures
        walk_mma_inv(
            l,
            env,
            rl,
            acc_regs,
            m_panels,
            n_panels,
            k_steps,
            lines,
            old_sa.push(cur),
            next,
            old_loads.push(item),
            steps,
            next_ks,
            start,
            (pc + 1) as usize,
        ),
{
    reveal(walk_mma_inv);
    lemma_mma_push_load_sorted(old_loads, steps, item);
    let new_sa = old_sa.push(cur);
    let new_loads = old_loads.push(item);
    let idx = old_loads.len() as int;
    assert forall|i: int| 0 <= i < new_loads.len() implies {
        let ld = #[trigger] new_loads[i];
        let sym = new_sa[ld.pc as int];
        let nsym = sym_next_at(new_sa, next, (pc + 1) as usize, ld.pc as int);
        &&& start <= ld.pc < pc + 1
        &&& nsym.r@.len() == sym.r@.len() && nsym.rd@ == sym.rd@ && nsym.p@ == sym.p@ && nsym.f@
            == sym.f@
        &&& (forall|r: int|
            0 <= r < sym.r@.len() ==> #[trigger] ldmatrix_r_slot_ok(sym, nsym, ld.dst_r4, r))
    } by {
        if i < idx {
            let ld = old_loads[i];
            assert(sym_next_at(new_sa, next, (pc + 1) as usize, ld.pc as int) == sym_next_at(
                old_sa,
                cur,
                pc,
                ld.pc as int,
            ));
        }
    }
    assert forall|i: int| 0 <= i < steps.len() implies {
        let st = #[trigger] steps[i];
        sym_subsumes(
            new_sa[st.pc as int],
            sym_next_at(new_sa, next, (pc + 1) as usize, st.pc as int),
        ) && new_loads[st.a_load_idx as int] == old_loads[st.a_load_idx as int]
            && new_loads[st.b_load_idx as int] == old_loads[st.b_load_idx as int]
    } by {
        let st = steps[i];
        assert(sym_next_at(new_sa, next, (pc + 1) as usize, st.pc as int) == sym_next_at(
            old_sa,
            cur,
            pc,
            st.pc as int,
        ));
    }
    assert forall|q: int|
        start <= q < pc + 1 && !(exists|i: int|
            0 <= i < new_loads.len() && (#[trigger] new_loads[i]).pc == q) && !(exists|i: int|
            0 <= i < steps.len() && (#[trigger] steps[i]).pc == q) implies pure_line_at(
        l,
        env,
        #[trigger] lines[q],
        new_sa[q],
        sym_next_at(new_sa, next, (pc + 1) as usize, q),
        false,
    ) by {
        assert(q != pc) by {
            if q == pc {
                assert(new_loads[idx].pc == q);
            }
        }
        assert(!(exists|i: int| 0 <= i < old_loads.len() && (#[trigger] old_loads[i]).pc == q)) by {
            if exists|i: int| 0 <= i < old_loads.len() && old_loads[i].pc == q {
                let i = choose|i: int| 0 <= i < old_loads.len() && old_loads[i].pc == q;
                assert(new_loads[i].pc == q);
            }
        }
        assert(sym_next_at(new_sa, next, (pc + 1) as usize, q) == sym_next_at(old_sa, cur, pc, q));
    }
}

proof fn lemma_walk_mma_step_sync(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    acc_regs: Seq<RegF32>,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    lines: Seq<FlatPtxLine>,
    old_sa: Seq<SymRegFile>,
    cur: SymRegFile,
    next: SymRegFile,
    loads: Seq<MmaLoadSite>,
    old_steps: Seq<MmaStepSite>,
    old_nks: Seq<u32>,
    start: usize,
    pc: usize,
    item: MmaStepSite,
)
    requires
        start <= pc < lines.len(),
        (pc as int) < usize::MAX as int,
        old_sa.len() == pc,
        1 <= m_panels <= 2 && 1 <= n_panels <= 4 && 1 <= k_steps <= 4,
        old_nks.len() == (m_panels as nat) * (n_panels as nat),
        walk_mma_inv(
            l,
            env,
            rl,
            acc_regs,
            m_panels,
            n_panels,
            k_steps,
            lines,
            old_sa,
            cur,
            loads,
            old_steps,
            old_nks,
            start,
            pc,
        ),
        item.pc == pc && (item.mp as nat) < m_panels as nat && (item.np as nat) < n_panels as nat
            && (item.ks as nat) < k_steps as nat,
        item.ks == old_nks[(item.mp as int) * (n_panels as int) + (item.np as int)],
        (item.a_load_idx as int) < loads.len() && (item.b_load_idx as int) < loads.len(),
        ({
            let a_ld = loads[item.a_load_idx as int];
            let b_ld = loads[item.b_load_idx as int];
            let acc_base = 4 * ((item.mp as int) * (n_panels as int) + (item.np as int));
            let b_r2 = if item.b_half == 0 {
                [b_ld.dst_r4[0], b_ld.dst_r4[2]]
            } else {
                [b_ld.dst_r4[1], b_ld.dst_r4[3]]
            };
            &&& a_ld.is_a && a_ld.panel == item.mp && a_ld.ks == item.ks
            &&& !b_ld.is_a && b_ld.ks == item.ks
            &&& (if n_panels == 1 {
                b_ld.panel == 0 && item.b_half == 0
            } else {
                b_ld.panel == item.np / 2 && item.b_half == item.np % 2
            })
            &&& a_ld.pc < pc && b_ld.pc < pc
            &&& mma_step_regs_live(lines, a_ld, b_ld, item)
            &&& f_slots_exact_acc(cur, acc_regs)
            &&& sym_subsumes(cur, next)
            &&& match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2: mb_r2, c_f4 },
                } => d_f4@ == seq![
                    acc_regs[acc_base],
                    acc_regs[acc_base + 1],
                    acc_regs[acc_base + 2],
                    acc_regs[acc_base + 3],
                ] && c_f4@ == d_f4@ && a_r4@ == a_ld.dst_r4@ && mb_r2@ == b_r2@,
                _ => false,
            }
        }),
    ensures
        walk_mma_inv(
            l,
            env,
            rl,
            acc_regs,
            m_panels,
            n_panels,
            k_steps,
            lines,
            old_sa.push(cur),
            next,
            loads,
            old_steps.push(item),
            old_nks.update(
                (item.mp as int) * (n_panels as int) + (item.np as int),
                (item.ks + 1) as u32,
            ),
            start,
            (pc + 1) as usize,
        ),
{
    reveal(walk_mma_inv);
    lemma_mma_push_step_sorted(loads, old_steps, item);
    let new_sa = old_sa.push(cur);
    let new_steps = old_steps.push(item);
    let pidx = (item.mp as int) * (n_panels as int) + (item.np as int);
    let new_nks = old_nks.update(pidx, (item.ks + 1) as u32);
    let idx = old_steps.len() as int;
    assert forall|i: int| 0 <= i < loads.len() implies {
        let ld = #[trigger] loads[i];
        sym_next_at(new_sa, next, (pc + 1) as usize, ld.pc as int) == sym_next_at(
            old_sa,
            cur,
            pc,
            ld.pc as int,
        )
    } by {};
    assert(0 <= pidx < old_nks.len()) by (nonlinear_arith)
        requires
            0 <= item.mp < m_panels,
            0 <= item.np < n_panels,
            pidx == (item.mp as int) * (n_panels as int) + (item.np as int),
            old_nks.len() == (m_panels as nat) * (n_panels as nat),
    ;
    assert forall|i: int| 0 <= i < new_steps.len() implies {
        let st = #[trigger] new_steps[i];
        &&& start <= st.pc < pc + 1
        &&& (st.ks as int) < new_nks[(st.mp as int) * (n_panels as int) + (st.np as int)] as int
        &&& sym_subsumes(
            new_sa[st.pc as int],
            sym_next_at(new_sa, next, (pc + 1) as usize, st.pc as int),
        )
    } by {
        if i < idx {
            let st = old_steps[i];
            let s_idx = (st.mp as int) * (n_panels as int) + (st.np as int);
            assert(0 <= s_idx < old_nks.len()) by (nonlinear_arith)
                requires
                    0 <= st.mp < m_panels,
                    0 <= st.np < n_panels,
                    s_idx == (st.mp as int) * (n_panels as int) + (st.np as int),
                    old_nks.len() == (m_panels as nat) * (n_panels as nat),
            ;
            assert(sym_next_at(new_sa, next, (pc + 1) as usize, st.pc as int) == sym_next_at(
                old_sa,
                cur,
                pc,
                st.pc as int,
            ));
        }
    }
    assert forall|mp2: int, np2: int, ks2: int|
        0 <= mp2 < m_panels as int && 0 <= np2 < n_panels as int && 0 <= ks2 < new_nks[mp2 * (
        n_panels as int) + np2] as int implies #[trigger] has_mma_step(
        new_steps,
        mp2 as u32,
        np2 as u32,
        ks2 as u32,
    ) by {
        reveal(has_mma_step);
        let k_idx = mp2 * (n_panels as int) + np2;
        assert(0 <= k_idx < old_nks.len()) by (nonlinear_arith)
            requires
                0 <= mp2 < m_panels as int,
                0 <= np2 < n_panels as int,
                k_idx == mp2 * (n_panels as int) + np2,
                old_nks.len() == (m_panels as nat) * (n_panels as nat),
        ;
        if mp2 == item.mp as int && np2 == item.np as int && ks2 == item.ks as int {
            assert(new_steps[idx].mp == mp2 as u32 && new_steps[idx].np == np2 as u32
                && new_steps[idx].ks == ks2 as u32);
        } else {
            if mp2 != item.mp as int || np2 != item.np as int {
                assert(k_idx != pidx) by (nonlinear_arith)
                    requires
                        0 <= mp2 < m_panels as int && 0 <= np2 < n_panels as int,
                        0 <= item.mp < m_panels && 0 <= item.np < n_panels,
                        mp2 != item.mp as int || np2 != item.np as int,
                        k_idx == mp2 * (n_panels as int) + np2,
                        pidx == (item.mp as int) * (n_panels as int) + (item.np as int),
                ;
            }
            assert(ks2 < old_nks[k_idx] as int);
            assert(has_mma_step(old_steps, mp2 as u32, np2 as u32, ks2 as u32));
            let j = choose|j: int|
                0 <= j < old_steps.len() && old_steps[j].mp == mp2 as u32 && old_steps[j].np
                    == np2 as u32 && old_steps[j].ks == ks2 as u32;
            assert(new_steps[j] == old_steps[j]);
        }
    }
    assert forall|q: int|
        start <= q < pc + 1 && !(exists|i: int|
            0 <= i < loads.len() && (#[trigger] loads[i]).pc == q) && !(exists|i: int|
            0 <= i < new_steps.len() && (#[trigger] new_steps[i]).pc == q) implies pure_line_at(
        l,
        env,
        #[trigger] lines[q],
        new_sa[q],
        sym_next_at(new_sa, next, (pc + 1) as usize, q),
        false,
    ) by {
        assert(q != pc) by {
            if q == pc {
                assert(new_steps[idx].pc == q);
            }
        }
        assert(!(exists|i: int| 0 <= i < old_steps.len() && (#[trigger] old_steps[i]).pc == q)) by {
            if exists|i: int| 0 <= i < old_steps.len() && old_steps[i].pc == q {
                let i = choose|i: int| 0 <= i < old_steps.len() && old_steps[i].pc == q;
                assert(new_steps[i].pc == q);
            }
        }
        assert(sym_next_at(new_sa, next, (pc + 1) as usize, q) == sym_next_at(old_sa, cur, pc, q));
    }
}

proof fn lemma_walk_mma_step_pure(
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    acc_regs: Seq<RegF32>,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    lines: Seq<FlatPtxLine>,
    old_sa: Seq<SymRegFile>,
    cur: SymRegFile,
    next: SymRegFile,
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
    next_ks: Seq<u32>,
    start: usize,
    pc: usize,
)
    requires
        start <= pc < lines.len(),
        (pc as int) < usize::MAX as int,
        old_sa.len() == pc,
        walk_mma_inv(
            l,
            env,
            rl,
            acc_regs,
            m_panels,
            n_panels,
            k_steps,
            lines,
            old_sa,
            cur,
            loads,
            steps,
            next_ks,
            start,
            pc,
        ),
        pure_line_at(l, env, lines[pc as int], cur, next, false),
    ensures
        walk_mma_inv(
            l,
            env,
            rl,
            acc_regs,
            m_panels,
            n_panels,
            k_steps,
            lines,
            old_sa.push(cur),
            next,
            loads,
            steps,
            next_ks,
            start,
            (pc + 1) as usize,
        ),
{
    reveal(walk_mma_inv);
    let new_sa = old_sa.push(cur);
    assert forall|i: int| 0 <= i < loads.len() implies sym_next_at(
        new_sa,
        next,
        (pc + 1) as usize,
        (#[trigger] loads[i]).pc as int,
    ) == sym_next_at(old_sa, cur, pc, loads[i].pc as int) by {};
    assert forall|i: int| 0 <= i < steps.len() implies sym_next_at(
        new_sa,
        next,
        (pc + 1) as usize,
        (#[trigger] steps[i]).pc as int,
    ) == sym_next_at(old_sa, cur, pc, steps[i].pc as int) by {};
    assert forall|q: int|
        start <= q < pc + 1 && !(exists|i: int|
            0 <= i < loads.len() && (#[trigger] loads[i]).pc == q) && !(exists|i: int|
            0 <= i < steps.len() && (#[trigger] steps[i]).pc == q) implies pure_line_at(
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

/// Walk the `MmaSync` compute region `(wait_full_pc + 2 .. arrive_empty_pc)`.
pub(super) fn walk_compute_mma(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    acc_regs: &Vec<RegF32>,
    m_panels: u32,
    n_panels: u32,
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
        1 <= m_panels <= 2 && (n_panels == 1 || n_panels == 2 || n_panels == 4),
        1 <= k_steps <= 4 && rl.tile_k == 16 * k_steps,
        rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
        rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
            && rl.slot_stride <= 1_048_576,
        rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n * rl.tile_k,
        acc_regs@.len() == 4 * (m_panels as nat) * (n_panels as nat),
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
                ComputeSites::Mma { loads, steps } => {
                    &&& loads@.len() > 0 && steps@.len() == (m_panels as nat) * (n_panels as nat)
                        * (k_steps as nat)
                    &&& start <= loads@[0].pc < arrive_empty_pc
                    &&& start <= steps@.last().pc < arrive_empty_pc
                    &&& mma_compute_sites_ok(
                        *rl,
                        m_panels,
                        n_panels,
                        k_steps,
                        acc_regs@,
                        lines@,
                        sa.push(cur_out),
                        start,
                        arrive_empty_pc,
                        loads@,
                        steps@,
                    )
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
    let row_kind_b = if n_panels == 1 {
        LocalMatRow::Lane8
    } else {
        LocalMatRow::Lane16
    };
    let b_panels: u32 = if n_panels == 1 {
        1
    } else {
        n_panels / 2
    };
    assert((m_panels as int) * (n_panels as int) * (k_steps as int) <= 32) by (nonlinear_arith)
        requires
            1 <= m_panels <= 2 && 1 <= n_panels <= 4 && 1 <= k_steps <= 4,
    ;
    let total_steps: usize = (m_panels * n_panels * k_steps) as usize;
    let num_panels: usize = (m_panels * n_panels) as usize;
    let mut next_ks: Vec<u32> = vec![0u32; num_panels];
    let mut loads: Vec<MmaLoadSite> = Vec::new();
    let mut steps: Vec<MmaStepSite> = Vec::new();
    proof {
        reveal(walk_mma_inv);
        lemma_mma_empty_sorted();
    }
    let mut cur = cur_in;
    let mut pc = start;
    while pc < arrive_empty_pc
        invariant
            start <= pc <= arrive_empty_pc < lines@.len(),
            sym_at@.len() == pc,
            sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            1 <= m_panels <= 2 && (n_panels == 1 || n_panels == 2 || n_panels == 4),
            1 <= k_steps <= 4 && rl.tile_k == 16 * k_steps,
            rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
            rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
                && rl.slot_stride <= 1_048_576,
            rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n * rl.tile_k,
            acc_regs@.len() == 4 * (m_panels as nat) * (n_panels as nat),
            row_kind_b == (if n_panels == 1 {
                LocalMatRow::Lane8
            } else {
                LocalMatRow::Lane16
            }),
            b_panels as nat == (if n_panels == 1 {
                1nat
            } else {
                (n_panels / 2) as nat
            }),
            total_steps as nat == (m_panels as nat) * (n_panels as nat) * (k_steps as nat),
            num_panels as nat == (m_panels as nat) * (n_panels as nat),
            next_ks@.len() == num_panels,
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> sym_dims_ok(#[trigger] sym_at@[k], p),
            forall|j: int| 0 <= j < loads@.len() ==> (#[trigger] loads@[j]).pc < pc,
            walk_mma_inv(
                l,
                *env,
                *rl,
                acc_regs@,
                m_panels,
                n_panels,
                k_steps,
                lines@,
                sym_at@,
                cur,
                loads@,
                steps@,
                next_ks@,
                start,
                pc,
            ),
        decreases arrive_empty_pc - pc,
    {
        match match_mma_line(&lines[pc]) {
            Some(MmaLineKind::Load { dst_r4, addr_r, trans }) => {
                if trans || (addr_r.id as usize) >= cur.r.len() {
                    return None;
                }
                if dst_r4[0].id == dst_r4[1].id || dst_r4[0].id == dst_r4[2].id || dst_r4[0].id
                    == dst_r4[3].id || dst_r4[1].id == dst_r4[2].id || dst_r4[1].id == dst_r4[3].id
                    || dst_r4[2].id == dst_r4[3].id {
                    return None;
                }
                if (dst_r4[0].id as usize) >= cur.r.len() || (dst_r4[1].id as usize) >= cur.r.len()
                    || (dst_r4[2].id as usize) >= cur.r.len() || (dst_r4[3].id as usize)
                    >= cur.r.len() {
                    return None;
                }
                let addr_sym = cur.r[addr_r.id as usize];
                let mut matched: Option<(bool, u32, u32)> = None;
                let mut ks: u32 = 0;
                while ks < k_steps && matched.is_none()
                    invariant
                        0 <= ks <= k_steps <= 4 && rl.tile_k == 16 * k_steps,
                        1 <= m_panels <= 2 && 1 <= b_panels <= 2,
                        rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
                            && rl.slot_stride <= 1_048_576,
                        rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n
                            * rl.tile_k,
                        rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
                        matched is Some ==> {
                            let (ia, pan, k_v) = matched->Some_0;
                            let ob = if ia {
                                rl.a_off
                            } else {
                                rl.b_off
                            };
                            let sw = if ia {
                                rl.swizzle_a
                            } else {
                                rl.swizzle_b
                            };
                            let rk = if ia {
                                LocalMatRow::Lane16
                            } else {
                                row_kind_b
                            };
                            &&& (k_v as nat) < k_steps as nat
                            &&& (if ia {
                                (pan as nat) < m_panels as nat
                            } else {
                                (pan as nat) < b_panels as nat
                            })
                            &&& addr_sym == (SymU32::SmemSwzAddr {
                                region: rl.arena_region,
                                slot_stride: rl.slot_stride,
                                tile_off: (ob as int + (pan as int) * 32 * (
                                rl.tile_k as int)) as u32,
                                row_kind: rk,
                                row_bytes: (2 * (rl.tile_k as int)) as u32,
                                col_off: (32 * (k_v as int)) as u32,
                                swizzle: sw,
                            })
                        },
                    decreases k_steps - ks,
                {
                    let mut mp: u32 = 0;
                    while mp < m_panels && matched.is_none()
                        invariant
                            0 <= mp <= m_panels <= 2 && ks < k_steps <= 4 && rl.tile_k == 16
                                * k_steps,
                            rl.a_off <= 1_048_576,
                            matched is Some ==> {
                                let (ia, pan, k_v) = matched->Some_0;
                                let ob = if ia {
                                    rl.a_off
                                } else {
                                    rl.b_off
                                };
                                let sw = if ia {
                                    rl.swizzle_a
                                } else {
                                    rl.swizzle_b
                                };
                                let rk = if ia {
                                    LocalMatRow::Lane16
                                } else {
                                    row_kind_b
                                };
                                &&& (k_v as nat) < k_steps as nat
                                &&& (if ia {
                                    (pan as nat) < m_panels as nat
                                } else {
                                    (pan as nat) < b_panels as nat
                                })
                                &&& addr_sym == (SymU32::SmemSwzAddr {
                                    region: rl.arena_region,
                                    slot_stride: rl.slot_stride,
                                    tile_off: (ob as int + (pan as int) * 32 * (
                                    rl.tile_k as int)) as u32,
                                    row_kind: rk,
                                    row_bytes: (2 * (rl.tile_k as int)) as u32,
                                    col_off: (32 * (k_v as int)) as u32,
                                    swizzle: sw,
                                })
                            },
                        decreases m_panels - mp,
                    {
                        assert((mp as int) * 32 * (rl.tile_k as int) <= 4096) by (nonlinear_arith)
                            requires
                                0 <= mp < 2 && 0 <= rl.tile_k <= 64,
                        ;
                        let want = SymU32::SmemSwzAddr {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            tile_off: rl.a_off + mp * 32 * rl.tile_k,
                            row_kind: LocalMatRow::Lane16,
                            row_bytes: 2 * rl.tile_k,
                            col_off: 32 * ks,
                            swizzle: rl.swizzle_a,
                        };
                        if eq_sym_u32(addr_sym, want) {
                            matched = Some((true, mp, ks));
                        }
                        mp += 1;
                    }
                    let mut bp: u32 = 0;
                    while bp < b_panels && matched.is_none()
                        invariant
                            0 <= bp <= b_panels <= 2 && ks < k_steps <= 4 && rl.tile_k == 16
                                * k_steps,
                            rl.b_off <= 1_048_576,
                            matched is Some ==> {
                                let (ia, pan, k_v) = matched->Some_0;
                                let ob = if ia {
                                    rl.a_off
                                } else {
                                    rl.b_off
                                };
                                let sw = if ia {
                                    rl.swizzle_a
                                } else {
                                    rl.swizzle_b
                                };
                                let rk = if ia {
                                    LocalMatRow::Lane16
                                } else {
                                    row_kind_b
                                };
                                &&& (k_v as nat) < k_steps as nat
                                &&& (if ia {
                                    (pan as nat) < m_panels as nat
                                } else {
                                    (pan as nat) < b_panels as nat
                                })
                                &&& addr_sym == (SymU32::SmemSwzAddr {
                                    region: rl.arena_region,
                                    slot_stride: rl.slot_stride,
                                    tile_off: (ob as int + (pan as int) * 32 * (
                                    rl.tile_k as int)) as u32,
                                    row_kind: rk,
                                    row_bytes: (2 * (rl.tile_k as int)) as u32,
                                    col_off: (32 * (k_v as int)) as u32,
                                    swizzle: sw,
                                })
                            },
                        decreases b_panels - bp,
                    {
                        assert((bp as int) * 32 * (rl.tile_k as int) <= 4096) by (nonlinear_arith)
                            requires
                                0 <= bp < 2 && 0 <= rl.tile_k <= 64,
                        ;
                        let want = SymU32::SmemSwzAddr {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            tile_off: rl.b_off + bp * 32 * rl.tile_k,
                            row_kind: row_kind_b,
                            row_bytes: 2 * rl.tile_k,
                            col_off: 32 * ks,
                            swizzle: rl.swizzle_b,
                        };
                        if eq_sym_u32(addr_sym, want) {
                            matched = Some((false, bp, ks));
                        }
                        bp += 1;
                    }
                    ks += 1;
                }
                let (is_a, panel, ld_ks) = matched?;
                let ghost old_sa = sym_at@;
                let ghost old_cur = cur;
                let ghost old_loads = loads@;
                let mut next = cur.clone_file();
                next.r.set(dst_r4[0].id as usize, SymU32::Unknown);
                next.r.set(dst_r4[1].id as usize, SymU32::Unknown);
                next.r.set(dst_r4[2].id as usize, SymU32::Unknown);
                next.r.set(dst_r4[3].id as usize, SymU32::Unknown);
                proof {
                    assert forall|r: int|
                        0 <= r < cur.r@.len() implies #[trigger] ldmatrix_r_slot_ok(
                        cur,
                        next,
                        dst_r4,
                        r,
                    ) by {};
                }
                sym_at.push(cur);
                cur = next;
                let item = MmaLoadSite { pc, is_a, panel, ks: ld_ks, dst_r4, addr_r };
                loads.push(item);
                proof {
                    lemma_walk_mma_step_load(
                        l,
                        *env,
                        *rl,
                        acc_regs@,
                        m_panels,
                        n_panels,
                        k_steps,
                        lines@,
                        old_sa,
                        old_cur,
                        cur,
                        old_loads,
                        steps@,
                        next_ks@,
                        start,
                        pc,
                        item,
                    );
                }
                pc += 1;
            },
            Some(MmaLineKind::Sync { d_f4, a_r4, b_r2, c_f4 }) => {
                // Find which panel (mp, np) owns d_f4 == c_f4.
                let mut found_panel: Option<(u32, u32)> = None;
                let mut mp: u32 = 0;
                while mp < m_panels && found_panel.is_none()
                    invariant
                        0 <= mp <= m_panels <= 2 && (n_panels == 1 || n_panels == 2 || n_panels
                            == 4),
                        acc_regs@.len() == 4 * (m_panels as nat) * (n_panels as nat),
                        found_panel is Some ==> {
                            let (pm, pn) = found_panel->Some_0;
                            let base = 4 * ((pm as int) * (n_panels as int) + (pn as int));
                            (pm as nat) < m_panels as nat && (pn as nat) < n_panels as nat && d_f4@
                                == seq![
                                acc_regs@[base],
                                acc_regs@[base + 1],
                                acc_regs@[base + 2],
                                acc_regs@[base + 3],
                            ] && c_f4@ == d_f4@
                        },
                    decreases m_panels - mp,
                {
                    let mut np: u32 = 0;
                    while np < n_panels && found_panel.is_none()
                        invariant
                            0 <= np <= n_panels && mp < m_panels <= 2 && (n_panels == 1 || n_panels
                                == 2 || n_panels == 4),
                            acc_regs@.len() == 4 * (m_panels as nat) * (n_panels as nat),
                            found_panel is Some ==> {
                                let (pm, pn) = found_panel->Some_0;
                                let base = 4 * ((pm as int) * (n_panels as int) + (pn as int));
                                (pm as nat) < m_panels as nat && (pn as nat) < n_panels as nat
                                    && d_f4@ == seq![
                                    acc_regs@[base],
                                    acc_regs@[base + 1],
                                    acc_regs@[base + 2],
                                    acc_regs@[base + 3],
                                ] && c_f4@ == d_f4@
                            },
                        decreases n_panels - np,
                    {
                        let base = (4 * (mp * n_panels + np)) as usize;
                        if d_f4[0].id == acc_regs[base].id && d_f4[1].id == acc_regs[base + 1].id
                            && d_f4[2].id == acc_regs[base + 2].id && d_f4[3].id == acc_regs[base
                            + 3].id && c_f4[0].id == d_f4[0].id && c_f4[1].id == d_f4[1].id
                            && c_f4[2].id == d_f4[2].id && c_f4[3].id == d_f4[3].id {
                            proof {
                                assert(d_f4@ =~= seq![
                                    acc_regs@[base as int],
                                    acc_regs@[base as int + 1],
                                    acc_regs@[base as int + 2],
                                    acc_regs@[base as int + 3],
                                ]);
                                assert(c_f4@ =~= d_f4@);
                            }
                            found_panel = Some((mp, np));
                        }
                        np += 1;
                    }
                    mp += 1;
                }
                let (pm, pn) = found_panel?;
                let pidx = (pm * n_panels + pn) as usize;
                let ks = next_ks[pidx];
                if ks >= k_steps {
                    return None;
                }
                let want_bp: u32 = if n_panels == 1 {
                    0
                } else {
                    pn / 2
                };
                let want_bh: u32 = if n_panels == 1 {
                    0
                } else {
                    pn % 2
                };
                // Find most recent matching A load and B load whose dst regs remained unwritten.
                let mut a_idx_opt: Option<usize> = None;
                let mut b_idx_opt: Option<usize> = None;
                let mut li: usize = 0;
                while li < loads.len()
                    invariant
                        0 <= li <= loads@.len(),
                        start <= pc < arrive_empty_pc < lines@.len(),
                        forall|j: int| 0 <= j < loads@.len() ==> loads@[j].pc < pc,
                        a_idx_opt is Some ==> {
                            let ai = a_idx_opt->Some_0 as int;
                            let a_ld = loads@[ai];
                            0 <= ai < loads@.len() && a_ld.is_a && a_ld.panel == pm && a_ld.ks == ks
                                && a_ld.dst_r4@ == a_r4@ && a_ld.pc < pc && (forall|pc2: int|
                                a_ld.pc < pc2 < pc ==> !line_writes_r(
                                    #[trigger] lines@[pc2],
                                    a_ld.dst_r4[0].id,
                                ) && !line_writes_r(lines@[pc2], a_ld.dst_r4[1].id)
                                    && !line_writes_r(lines@[pc2], a_ld.dst_r4[2].id)
                                    && !line_writes_r(lines@[pc2], a_ld.dst_r4[3].id))
                        },
                        b_idx_opt is Some ==> {
                            let bi = b_idx_opt->Some_0 as int;
                            let b_ld = loads@[bi];
                            let br = if want_bh == 0 {
                                [b_ld.dst_r4[0], b_ld.dst_r4[2]]
                            } else {
                                [b_ld.dst_r4[1], b_ld.dst_r4[3]]
                            };
                            0 <= bi < loads@.len() && !b_ld.is_a && b_ld.panel == want_bp && b_ld.ks
                                == ks && br@ == b_r2@ && b_ld.pc < pc && (forall|pc2: int|
                                b_ld.pc < pc2 < pc ==> !line_writes_r(
                                    #[trigger] lines@[pc2],
                                    br[0].id,
                                ) && !line_writes_r(lines@[pc2], br[1].id))
                        },
                    decreases loads@.len() - li,
                {
                    let ld = loads[li];
                    if ld.is_a && ld.panel == pm && ld.ks == ks && ld.dst_r4[0].id == a_r4[0].id
                        && ld.dst_r4[1].id == a_r4[1].id && ld.dst_r4[2].id == a_r4[2].id
                        && ld.dst_r4[3].id == a_r4[3].id && check_r_unwritten(
                        lines,
                        ld.pc,
                        pc,
                        ld.dst_r4[0].id,
                    ) && check_r_unwritten(lines, ld.pc, pc, ld.dst_r4[1].id) && check_r_unwritten(
                        lines,
                        ld.pc,
                        pc,
                        ld.dst_r4[2].id,
                    ) && check_r_unwritten(lines, ld.pc, pc, ld.dst_r4[3].id) {
                        proof {
                            assert(ld.dst_r4@ =~= a_r4@);
                        }
                        a_idx_opt = Some(li);
                    }
                    if !ld.is_a && ld.panel == want_bp && ld.ks == ks {
                        let br = if want_bh == 0 {
                            [ld.dst_r4[0], ld.dst_r4[2]]
                        } else {
                            [ld.dst_r4[1], ld.dst_r4[3]]
                        };
                        if br[0].id == b_r2[0].id && br[1].id == b_r2[1].id && check_r_unwritten(
                            lines,
                            ld.pc,
                            pc,
                            br[0].id,
                        ) && check_r_unwritten(lines, ld.pc, pc, br[1].id) {
                            proof {
                                assert(br@ =~= b_r2@);
                            }
                            b_idx_opt = Some(li);
                        }
                    }
                    li += 1;
                }
                let a_load_idx = a_idx_opt?;
                let b_load_idx = b_idx_opt?;
                if !check_f_slots_exact_acc(&cur, acc_regs) {
                    return None;
                }
                let ghost old_sa = sym_at@;
                let ghost old_cur = cur;
                let ghost old_steps = steps@;
                let ghost old_nks = next_ks@;
                next_ks.set(pidx, ks + 1);
                let next = cur.clone_file();
                proof {
                    lemma_sym_subsumes_eq(cur, next);
                }
                sym_at.push(cur);
                cur = next;
                let item = MmaStepSite {
                    pc,
                    mp: pm,
                    np: pn,
                    ks,
                    a_load_idx,
                    b_load_idx,
                    b_half: want_bh,
                };
                proof {
                    lemma_mma_step_regs_live_intro(
                        lines@,
                        loads@[a_load_idx as int],
                        loads@[b_load_idx as int],
                        item,
                    );
                }
                steps.push(item);
                proof {
                    lemma_walk_mma_step_sync(
                        l,
                        *env,
                        *rl,
                        acc_regs@,
                        m_panels,
                        n_panels,
                        k_steps,
                        lines@,
                        old_sa,
                        old_cur,
                        cur,
                        loads@,
                        old_steps,
                        old_nks,
                        start,
                        pc,
                        item,
                    );
                }
                pc += 1;
            },
            None => {
                let ghost old_sa = sym_at@;
                let ghost old_cur = cur;
                let next = step_pure_line_exec(&cur, &lines[pc], l, env, false)?;
                sym_at.push(cur);
                cur = next;
                proof {
                    lemma_walk_mma_step_pure(
                        l,
                        *env,
                        *rl,
                        acc_regs@,
                        m_panels,
                        n_panels,
                        k_steps,
                        lines@,
                        old_sa,
                        old_cur,
                        cur,
                        loads@,
                        steps@,
                        next_ks@,
                        start,
                        pc,
                    );
                }
                pc += 1;
            },
        }
    }
    if loads.is_empty() || steps.len() != total_steps {
        return None;
    }
    let mut pi: usize = 0;
    while pi < num_panels
        invariant
            0 <= pi <= num_panels && next_ks@.len() == num_panels,
            forall|k: int| 0 <= k < pi ==> next_ks@[k] == k_steps,
        decreases num_panels - pi,
    {
        if next_ks[pi] != k_steps {
            return None;
        }
        pi += 1;
    }
    let ghost loads_v = loads@;
    let ghost steps_v = steps@;
    let comp = ComputeSites::Mma { loads, steps };
    proof {
        reveal(walk_mma_inv);
        assert forall|mp: int, np: int, ks: int|
            0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks
                < k_steps as int implies #[trigger] has_mma_step(
            steps_v,
            mp as u32,
            np as u32,
            ks as u32,
        ) by {
            reveal(has_mma_step);
            let k_idx = mp * (n_panels as int) + np;
            assert(0 <= k_idx < num_panels);
            assert(next_ks@[k_idx] == k_steps);
        }
        assert(mma_compute_sites_ok(
            *rl,
            m_panels,
            n_panels,
            k_steps,
            acc_regs@,
            lines@,
            sym_at@.push(cur),
            start,
            arrive_empty_pc,
            loads_v,
            steps_v,
        )) by {
            reveal(mma_compute_sites_ok);
            let sa_ext = sym_at@.push(cur);
            assert forall|i: int| 0 <= i < loads_v.len() implies {
                let pc = (#[trigger] loads_v[i]).pc;
                sa_ext[pc as int] == sym_at@[pc as int] && sa_ext[(pc + 1) as int] == sym_next_at(
                    sym_at@,
                    cur,
                    arrive_empty_pc,
                    pc as int,
                )
            } by {}
            assert forall|i: int| 0 <= i < steps_v.len() implies {
                let pc = (#[trigger] steps_v[i]).pc;
                sa_ext[pc as int] == sym_at@[pc as int] && sa_ext[(pc + 1) as int] == sym_next_at(
                    sym_at@,
                    cur,
                    arrive_empty_pc,
                    pc as int,
                )
            } by {}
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
            assert(!(exists|i: int| 0 <= i < loads_v.len() && (#[trigger] loads_v[i]).pc == q)) by {
                if exists|i: int| 0 <= i < loads_v.len() && loads_v[i].pc == q {
                    let i = choose|i: int| 0 <= i < loads_v.len() && loads_v[i].pc == q;
                    match &comp {
                        ComputeSites::Mma { loads: l2, .. } => {
                            assert(l2@[i].pc == q as usize);
                        },
                        _ => {},
                    }
                    assert(is_compute_pc(&comp, q as usize));
                }
            }
            assert(!(exists|i: int| 0 <= i < steps_v.len() && (#[trigger] steps_v[i]).pc == q)) by {
                if exists|i: int| 0 <= i < steps_v.len() && steps_v[i].pc == q {
                    let i = choose|i: int| 0 <= i < steps_v.len() && steps_v[i].pc == q;
                    match &comp {
                        ComputeSites::Mma { steps: s2, .. } => {
                            assert(s2@[i].pc == q as usize);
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

} // verus!
