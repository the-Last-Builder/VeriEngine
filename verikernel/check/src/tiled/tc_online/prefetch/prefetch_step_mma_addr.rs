//! Swizzled row providers, byte readability and BF16 fragment coordinates.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_service_tile::*;
use super::prefetch_ring_tma::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_tiles::*;
use super::v_transpose_addr::*;
use crate::swizzle::*;
use crate::tiled::pipeline::cta_mma_inv::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_matrix_rows(x: PfMmaCtx, ld: PfLdSite) -> Seq<int> {
    matrix::rows(mma_warp0_ws(x.pre), ld.addr_r)
}

pub(super) open spec fn pf_matrix_base(x: PfMmaCtx, b: bool) -> int {
    let rc = x.se.rc;
    if b {
        pf_slot_b(&rc.l, rc.place, rc.lay, x.slot())
    } else {
        pf_slot_a(&rc.l, rc.place, rc.lay, x.slot())
    }
}

pub(super) open spec fn pf_matrix_cell(x: PfMmaCtx, ld: PfLdSite, t: int, i: int, h: int) -> bool {
    let ma = matrix::matrix_addr(pf_matrix_rows(x, ld), false, t, i, h);
    let pi = ld.panel as int + if ld.is_b {
        2int
    } else {
        0int
    };
    let (bits, ideal) = pf_ld_frag_cell(x.se.rc, x.g.ring.cons_k, ld.ks as int, pi, t, i, h);
    &&& smem_halves(x.pre.smem).dom().contains(ma)
    &&& smem_halves(x.pre.smem)[ma] as int == bits
    &&& smem_ideal_typed(Storage::Bf16, x.pre.smem_ideal, ma) == Some(ideal)
}

pub(super) open spec fn pf_matrix_ready(x: PfMmaCtx, ld: PfLdSite) -> bool {
    let rc = x.se.rc;
    let ws = mma_warp0_ws(x.pre);
    let rows = pf_matrix_rows(x, ld);
    let ar = placement::general_binding(&rc.l, rc.place, rc.lay.arena_region);
    let base = pf_matrix_base(x, ld.is_b);
    &&& ld.pc == x.pc() && ld.panel < 2 && ld.ks < 4
    &&& x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { addr_r: ld.addr_r, dst_r4: ld.dst_r4, trans: false },
    })
    &&& ar is Some && matrix::valid_rows(ar->Some_0, ws, ld.addr_r)
    &&& matrix::destinations(ws, ld.dst_r4)
    &&& matrix::footprint(rows).subset_of(smem_halves(x.pre.smem).dom())
    &&& (forall|p: int|
        0 <= p < 32 ==> {
            let a = #[trigger] rows[p];
            &&& spec_current_r(x.pre.threads[p], ld.addr_r) == Ok(a)
            &&& base <= a && a + 16 <= base + 4096
            &&& smem_free_of_pending_loads(x.pre.pending_loads, a, 16)
            &&& forall|b: int|
                a <= b < a + 16 ==> #[trigger] smem_byte_readable(
                    vclock_join_range(x.pre.vclock, 0, 32, 32),
                    tma_acq_join_range(x.pre.tma_acquired, 0, 32),
                    x.pre,
                    b,
                    false,
                )
        })
    &&& (forall|t: int, i: int, h: int|
        0 <= t < 32 && 0 <= i < 4 && 0 <= h < 2 ==> #[trigger] pf_matrix_cell(x, ld, t, i, h))
}

spec fn row_offset(ld: PfLdSite, p: int) -> int {
    (16 * (ld.panel as int) + p % 16) * 128 + 32 * (ld.ks as int) + 16 * (p / 16)
}

proof fn lemma_readable(x: PfMmaCtx, plan: &PrefetchPlan, b: bool, a: int)
    requires
        x.ready(plan),
        pf_matrix_base(x, b) <= a < pf_matrix_base(x, b) + 4096,
        x.pre.smem.dom().contains(a),
    ensures
        smem_byte_readable(
            vclock_join_range(x.pre.vclock, 0, 32, 32),
            tma_acq_join_range(x.pre.tma_acquired, 0, 32),
            x.pre,
            a,
            false,
        ),
{
    let rc = x.se.rc;
    let pre = x.pre;
    let si = x.slot();
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
    let lap = x.g.ring.cons_k / (rc.lay.stages as nat);
    assert(!pre.smem_last_write.dom().contains(a) && (pre.smem_tma_sync.dom().contains(a)
        ==> pre.smem_tma_sync[a].0 == mb && pre.smem_tma_sync[a].1 <= lap)) by {
        reveal(pf_ring_slot_tracking);
        assert(pf_matrix_base(x, false) == pf_slot_a(&rc.l, rc.place, rc.lay, si));
    }
    assert(tma_has_acquired(pre.tma_acquired[0], mb, lap));
    lemma_tma_acq_join_ge(pre.tma_acquired, 0, 32, 0, mb, lap);
}

proof fn lemma_row_free(x: PfMmaCtx, plan: &PrefetchPlan, b: bool, a: int)
    requires
        x.ready(plan),
        pf_matrix_base(x, b) <= a && a + 16 <= pf_matrix_base(x, b) + 4096,
    ensures
        smem_free_of_pending_loads(x.pre.pending_loads, a, 16),
{
    let loads = x.pre.pending_loads;
    assert forall|i: int| 0 <= i < loads.len() implies !spans_overlap(
        (#[trigger] loads[i]).smem_addr,
        loads[i].total_bytes,
        a,
        16,
    ) by {
        let (si, is_b) = lemma_pf_pending_owner(x.se.rc, x.g.ring, x.pre, i);
        assert(si != x.slot());
        lemma_pf_slot_spans_disjoint(x.se.rc, si, is_b, x.slot(), b);
    }
}

/// Relocate the symbolic tile-relative swizzle to the aligned physical slot.
proof fn lemma_row_addr(base: int, ld: PfLdSite, p: int)
    requires
        0 <= base && base % 1024 == 0,
        ld.panel < 2 && ld.ks < 4,
        0 <= p < 32,
    ensures
        ({
            let off = row_offset(ld, p);
            let a = base + tma_swizzle_addr(off, SwizzleKind::Xor128B);
            &&& a == tma_swizzle_addr(base + off, SwizzleKind::Xor128B)
            &&& a % 16 == 0 && base <= a && a + 16 <= base + 4096
            &&& (forall|j: int|
                0 <= j < 8 ==> a + 2 * j == #[trigger] tma_swizzle_addr(
                    base + off + 2 * j,
                    SwizzleKind::Xor128B,
                ))
        }),
{
    hide(tma_swizzle_addr);
    let kind = SwizzleKind::Xor128B;
    let row = 16 * (ld.panel as int) + p % 16;
    let col = 16 * (ld.ks as int) + 8 * (p / 16);
    let lin = base + row_offset(ld, p);
    assert(lin == base + row * 128 + 2 * col);
    lemma_tma_tile_swizzle_match(kind, base, row, 2 * col, 32, 128);
    lemma_tma_tile_swizzle_match(kind, 0, row, 2 * col, 32, 128);
    lemma_swizzle_row_in_range(kind, base, 32, 64, row, col);
    assert forall|j: int| 0 <= j < 8 implies tma_swizzle_addr(lin, kind) + 2 * j
        == #[trigger] tma_swizzle_addr(lin + 2 * j, kind) by {
        lemma_swizzle_intra16(kind, lin, 2 * j);
    }
}

proof fn lemma_ld_tags(x: PfMmaCtx, plan: &PrefetchPlan, li: int)
    requires
        x.ready(plan),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
    ensures
        ({
            let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
            let sym = plan.sym_at@[x.pc() as int];
            let d = ld.dst_r4;
            &&& ld.panel == (li % 4) % 2 && ld.ks == li / 4 && ld.is_b == (li % 4 >= 2)
            &&& x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { addr_r: ld.addr_r, dst_r4: d, trans: false },
            })
            &&& ld.addr_r.id < sym.r@.len()
            &&& sym.r@[ld.addr_r.id as int] == (PfSymU32::SwzAddr {
                region: plan.lay.arena_region,
                slot_kind: 1,
                stride: plan.lay.slot_stride,
                off: if ld.is_b {
                    plan.lay.b_off
                } else {
                    0u32
                },
                row_mode: 0,
                row_extra: (16 * (ld.panel as int)) as u32,
                col_off: (32 * (ld.ks as int)) as u32,
            })
            &&& d[0].id != d[1].id && d[0].id != d[2].id && d[0].id != d[3].id
            &&& d[1].id != d[2].id && d[1].id != d[3].id && d[2].id != d[3].id
            &&& (forall|j: int| 0 <= j < 4 ==> (#[trigger] d[j]).id < sym.r@.len())
        }),
{
    reveal(pf_compute_valid);
}

proof fn lemma_matrix_registers(x: PfMmaCtx, plan: &PrefetchPlan, li: int)
    requires
        x.ready(plan),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
    ensures
        ({
            let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
            let rc = x.se.rc;
            let base = pf_matrix_base(x, ld.is_b);
            let ws = mma_warp0_ws(x.pre);
            let rows = pf_matrix_rows(x, ld);
            &&& ld.panel == (li % 4) % 2 && ld.ks == li / 4 && ld.is_b == (li % 4 >= 2)
            &&& x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 {
                    addr_r: ld.addr_r,
                    dst_r4: ld.dst_r4,
                    trans: false,
                },
            })
            &&& matrix::destinations(ws, ld.dst_r4)
            &&& (forall|p: int|
                0 <= p < 32 ==> spec_current_r(x.pre.threads[p], ld.addr_r) == Ok(
                    #[trigger] rows[p],
                ) && rows[p] == base + tma_swizzle_addr(row_offset(ld, p), SwizzleKind::Xor128B))
        }),
{
    hide(tma_swizzle_addr);
    let rc = x.se.rc;
    let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
    let base = pf_matrix_base(x, ld.is_b);
    let rows = pf_matrix_rows(x, ld);
    let ws = mma_warp0_ws(x.pre);
    let sym = plan.sym_at@[x.pc() as int];
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_ld_tags(x, plan, li);
    assert(ws.threads =~= x.pre.threads);
    assert forall|p: int| 0 <= p < 32 implies spec_current_r(x.pre.threads[p], ld.addr_r) == Ok(
        #[trigger] rows[p],
    ) && rows[p] == base + tma_swizzle_addr(row_offset(ld, p), SwizzleKind::Xor128B)
        && x.pre.threads[p].r.len() == sym.r@.len() by {
        let ac = PfAgreeCtx {
            l: rc.l,
            place: rc.place,
            ctx: x.se.contexts[p],
            ec: pf_eval_ctx(rc, x.g, p),
        };
        let iv = IdealValues { regs: x.pre.ideal_regs[p], words: x.pre.global_ideal };
        lemma_pf_sym_extract(x.se, plan, x.g, x.pre, p);
        lemma_pf_agrees_dims(&sym, ac, x.pre.threads[p], iv);
        assert(ac.ctx.coords.lane_id == p);
        assert(ac.ec.iter == x.g.ring.cons_k);
        assert(pf_eval_u32(&rc.l, rc.place, ac.ctx, ac.ec, sym.r@[ld.addr_r.id as int]) == Some(
            base + tma_swizzle_addr(row_offset(ld, p), SwizzleKind::Xor128B),
        ));
        lemma_pf_agrees_r(&sym, ac, x.pre.threads[p], iv, ld.addr_r);
    }
    assert forall|p: int| 0 <= p < 32 implies (#[trigger] ws.threads[p]).r.len()
        == sym.r@.len() by {
        assert(rows[p] == spec_current_r(x.pre.threads[p], ld.addr_r)->Ok_0);
    }
}

proof fn lemma_matrix_half(x: PfMmaCtx, plan: &PrefetchPlan, ld: PfLdSite, p: int, j: int)
    requires
        x.ready(plan),
        ld.panel < 2 && ld.ks < 4,
        0 <= p < 32,
        0 <= j < 8,
    ensures
        ({
            let ma = tma_swizzle_addr(
                pf_matrix_base(x, ld.is_b) + row_offset(ld, p) + 2 * j,
                SwizzleKind::Xor128B,
            );
            let lane = 4 * (p % 8) + j / 2;
            let pi = ld.panel as int + if ld.is_b {
                2int
            } else {
                0int
            };
            let (bits, ideal) = pf_ld_frag_cell(
                x.se.rc,
                x.g.ring.cons_k,
                ld.ks as int,
                pi,
                lane,
                p / 8,
                j % 2,
            );
            &&& smem_halves(x.pre.smem).dom().contains(ma)
            &&& smem_halves(x.pre.smem)[ma] as int == bits
            &&& smem_ideal_typed(Storage::Bf16, x.pre.smem_ideal, ma) == Some(ideal)
        }),
{
    hide(tma_swizzle_addr);
    let rc = x.se.rc;
    let k = x.g.ring.cons_k;
    let si = x.slot();
    let stages = rc.lay.stages as nat;
    let r = 16 * (ld.panel as int) + p % 16;
    let col = 16 * (ld.ks as int) + 8 * (p / 16) + j;
    assert(k == x.g.ring.slots[si as int].lap * stages + si) by {
        lemma_fundamental_div_mod(k as int, stages as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(stages as int, (k / stages) as int);
    }
    assert(row_offset(ld, p) + 2 * j == (r * 64 + col) * 2);
    reveal(pf_ring_slots_tiles);
    let addr = tma_swizzle_addr(
        pf_matrix_base(x, ld.is_b) + (r * 64 + col) * 2,
        SwizzleKind::Xor128B,
    );
    if ld.is_b {
        assert(pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, x.pre));
        reveal(pf_tile_b_loaded);
        assert(smem_halves(x.pre.smem).dom().contains(addr));
    } else {
        assert(pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, x.pre));
        reveal(pf_tile_a_loaded);
        assert(smem_halves(x.pre.smem).dom().contains(addr));
    }
}

#[verifier::rlimit(30)]
pub(super) proof fn lemma_matrix_ready(x: PfMmaCtx, plan: &PrefetchPlan, li: int)
    requires
        x.ready(plan),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
    ensures
        pf_matrix_ready(x, plan.flavor->MmaScalarEpi_ld_sites@[li]),
{
    hide(tma_swizzle_addr);
    let rc = x.se.rc;
    let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
    let base = pf_matrix_base(x, ld.is_b);
    let rows = pf_matrix_rows(x, ld);
    let ws = mma_warp0_ws(x.pre);
    lemma_matrix_registers(x, plan, li);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(0 <= base && base % 1024 == 0);
    assert(ws.threads =~= x.pre.threads);
    assert forall|p: int| 0 <= p < 32 implies {
        let a = #[trigger] rows[p];
        &&& base <= a && a + 16 <= base + 4096 && a % 16 == 0
        &&& smem_free_of_pending_loads(x.pre.pending_loads, a, 16)
        &&& (forall|j: int|
            0 <= j < 8 ==> #[trigger] smem_halves(x.pre.smem).dom().contains(a + 2 * j))
        &&& forall|b: int|
            a <= b < a + 16 ==> #[trigger] smem_byte_readable(
                vclock_join_range(x.pre.vclock, 0, 32, 32),
                tma_acq_join_range(x.pre.tma_acquired, 0, 32),
                x.pre,
                b,
                false,
            )
    } by {
        let a = rows[p];
        lemma_row_addr(base, ld, p);
        lemma_row_free(x, plan, ld.is_b, a);
        assert forall|j: int| 0 <= j < 8 implies #[trigger] smem_halves(x.pre.smem).dom().contains(
            a + 2 * j,
        ) by {
            lemma_matrix_half(x, plan, ld, p, j);
        }
        assert forall|b: int| a <= b < a + 16 implies #[trigger] smem_byte_readable(
            vclock_join_range(x.pre.vclock, 0, 32, 32),
            tma_acq_join_range(x.pre.tma_acquired, 0, 32),
            x.pre,
            b,
            false,
        ) by {
            assert(smem_halves(x.pre.smem).dom().contains(a + 2 * ((b - a) / 2)));
            lemma_readable(x, plan, ld.is_b, b);
        }
    }
    assert forall|a: int| #[trigger] matrix::footprint(rows).contains(a) implies smem_halves(
        x.pre.smem,
    ).dom().contains(a) by {
        let p = choose|p: int| matrix::in_row(rows, p, a);
        assert(a == rows[p] + 2 * ((a - rows[p]) / 2));
        assert(smem_halves(x.pre.smem).dom().contains(rows[p] + 2 * ((a - rows[p]) / 2)));
    }
    assert forall|t: int, i: int, h: int|
        0 <= t < 32 && 0 <= i < 4 && 0 <= h < 2 implies #[trigger] pf_matrix_cell(
        x,
        ld,
        t,
        i,
        h,
    ) by {
        let (p, j) = matrix::matrix_coord(false, t, i, h);
        lemma_matrix_half(x, plan, ld, p, j);
        lemma_row_addr(base, ld, p);
        assert(rows[p] + 2 * j == tma_swizzle_addr(
            base + row_offset(ld, p) + 2 * j,
            SwizzleKind::Xor128B,
        ));
        assert(4 * (p % 8) + j / 2 == t && p / 8 == i && j % 2 == h);
    }
}

} // verus!
