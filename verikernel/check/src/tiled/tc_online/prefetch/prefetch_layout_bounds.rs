//! Alignment and disjointness proofs for the ring and epilogue regions.
use super::prefetch_layout::*;
use super::tma_epi_types::*;
use super::v_transpose_addr::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: `base % align == 0 && align % d == 0 && align > 0 && d > 0 ==> base % d == 0`.
proof fn lemma_pf_align_div(base: int, align: int, d: int)
    requires
        d > 0 && align > 0 && align % d == 0 && base % align == 0,
    ensures
        base % d == 0,
{
    lemma_fundamental_div_mod(base, align);
    lemma_fundamental_div_mod(align, d);
    let q = base / align;
    let a = align / d;
    assert(base == (q * a) * d) by (nonlinear_arith)
        requires
            base == align * q,
            align == d * a,
    ;
    lemma_fundamental_div_mod_converse(base, d, q * a, 0);
}

/// Helper: slot & epilogue sub-span bounds and 1024B alignment inside `ar`.
proof fn lemma_pf_slot_epi_bounds(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    lay: PrefetchLayout,
)
    requires
        lay.valid(s, l, cs),
        placement::general_binding(l, place, lay.arena_region) is Some,
        placement::general_binding(l, place, lay.full_region) is Some,
        placement::general_binding(l, place, lay.empty_region) is Some,
        ({
            let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
            let fb = placement::general_binding(l, place, lay.full_region)->Some_0;
            let eb = placement::general_binding(l, place, lay.empty_region)->Some_0;
            &&& ar.base % 1024 == 0 && fb.base % 8 == 0 && eb.base % 8 == 0
            &&& fb.bytes >= (lay.stages as nat) * 8 && eb.bytes >= (lay.stages as nat) * 8
            &&& ar.bytes >= if lay.is_tma_epi() {
                (lay.epi_off as nat) + (lay.n_blks as nat) * 8192
            } else {
                (lay.stages as nat) * (lay.slot_stride as nat)
            }
        }),
    ensures
        ({
            let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
            let fb = placement::general_binding(l, place, lay.full_region)->Some_0;
            let eb = placement::general_binding(l, place, lay.empty_region)->Some_0;
            &&& (forall|si: nat|
                #![trigger pf_full_bar(l, place, lay, si)]
                #![trigger pf_empty_bar(l, place, lay, si)]
                #![trigger pf_slot_a(l, place, lay, si)]
                #![trigger pf_slot_b(l, place, lay, si)]
                si < lay.stages as nat ==> {
                    let fa = pf_full_bar(l, place, lay, si);
                    let ea = pf_empty_bar(l, place, lay, si);
                    let sa = pf_slot_a(l, place, lay, si);
                    let sb = pf_slot_b(l, place, lay, si);
                    &&& fb.base <= fa && fa + 8 <= fb.base + fb.bytes && fa % 8 == 0
                    &&& eb.base <= ea && ea + 8 <= eb.base + eb.bytes && ea % 8 == 0
                    &&& ar.base <= sa && sa + lay.a_bytes <= sb && sb + lay.b_bytes <= ar.base
                        + ar.bytes
                    &&& sa % 1024 == 0 && sb % 1024 == 0
                    &&& smem_span_bound(l, place, sa, lay.a_bytes as nat)
                    &&& smem_span_bound(l, place, sb, lay.b_bytes as nat)
                })
            &&& (forall|blk: nat|
                #![trigger pf_epi_blk(l, place, lay, blk)]
                blk < lay.n_blks as nat ==> {
                    let bx = pf_epi_blk(l, place, lay, blk);
                    &&& ar.base + (lay.stages as int) * (lay.slot_stride as int) <= bx
                    &&& bx + 8192 <= ar.base + ar.bytes
                    &&& bx % 1024 == 0
                    &&& smem_span_bound(l, place, bx, 8192)
                })
        }),
{
    reveal(PrefetchLayout::valid);
    let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
    let fb = placement::general_binding(l, place, lay.full_region)->Some_0;
    let eb = placement::general_binding(l, place, lay.empty_region)->Some_0;
    assert forall|si: nat|
        #![trigger pf_full_bar(l, place, lay, si)]
        #![trigger pf_empty_bar(l, place, lay, si)]
        #![trigger pf_slot_a(l, place, lay, si)]
        #![trigger pf_slot_b(l, place, lay, si)]
        si < lay.stages as nat implies {
        let fa = pf_full_bar(l, place, lay, si);
        let ea = pf_empty_bar(l, place, lay, si);
        let sa = pf_slot_a(l, place, lay, si);
        let sb = pf_slot_b(l, place, lay, si);
        &&& fb.base <= fa && fa + 8 <= fb.base + fb.bytes && fa % 8 == 0
        &&& eb.base <= ea && ea + 8 <= eb.base + eb.bytes && ea % 8 == 0
        &&& ar.base <= sa && sa + lay.a_bytes <= sb && sb + lay.b_bytes <= ar.base + ar.bytes
        &&& sa % 1024 == 0 && sb % 1024 == 0
        &&& smem_span_bound(l, place, sa, lay.a_bytes as nat)
        &&& smem_span_bound(l, place, sb, lay.b_bytes as nat)
    } by {
        let sa = pf_slot_a(l, place, lay, si);
        assert((si as int) * (lay.slot_stride as int) + (lay.slot_stride as int) <= (
        lay.stages as int) * (lay.slot_stride as int)) by (nonlinear_arith)
            requires
                si < lay.stages as nat,
                lay.slot_stride >= 0,
        ;
        lemma_fundamental_div_mod(lay.slot_stride as int, 1024);
        lemma_fundamental_div_mod(ar.base as int, 1024);
        let qa = (ar.base as int) / 1024 + (si as int) * ((lay.slot_stride as int) / 1024);
        assert(sa == 1024 * qa) by (nonlinear_arith)
            requires
                ar.base as int == 1024 * ((ar.base as int) / 1024),
                lay.slot_stride as int == 1024 * ((lay.slot_stride as int) / 1024),
                sa == (ar.base as int) + (si as int) * (lay.slot_stride as int),
                qa == (ar.base as int) / 1024 + (si as int) * ((lay.slot_stride as int) / 1024),
        ;
        lemma_mod_multiples_basic(qa, 1024);
        assert(placement::general_binding(l, place, lay.arena_region) == Some(ar));
    }
    assert forall|blk: nat|
        #![trigger pf_epi_blk(l, place, lay, blk)]
        blk < lay.n_blks as nat implies {
        let bx = pf_epi_blk(l, place, lay, blk);
        &&& ar.base + (lay.stages as int) * (lay.slot_stride as int) <= bx
        &&& bx + 8192 <= ar.base + ar.bytes
        &&& bx % 1024 == 0
        &&& smem_span_bound(l, place, bx, 8192)
    } by {
        assert(placement::general_binding(l, place, lay.arena_region) == Some(ar));
    }
}

/// Complete pairwise disjointness & alignment of all ring barriers, slots, and epilogue boxes.
pub proof fn lemma_pf_regions_disjoint(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    lay: PrefetchLayout,
)
    requires
        lay.valid(s, l, cs),
        placement::general_admissible(l, place),
    ensures
        placement::general_binding(l, place, lay.full_region) is Some,
        placement::general_binding(l, place, lay.empty_region) is Some,
        placement::general_binding(l, place, lay.arena_region) is Some,
        lay.is_tma_epi() ==> placement::general_binding(
            l,
            place,
            lay.epi_bar_region->Some_0,
        ) is Some,
        ({
            let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
            let fb = placement::general_binding(l, place, lay.full_region)->Some_0;
            let eb = placement::general_binding(l, place, lay.empty_region)->Some_0;
            &&& ar.base % 1024 == 0 && fb.base % 8 == 0 && eb.base % 8 == 0
            &&& (ar.base as int) + (ar.bytes as int) <= 4294967296
            &&& (fb.base as int) + (fb.bytes as int) <= 4294967296
            &&& (eb.base as int) + (eb.bytes as int) <= 4294967296
            &&& (ar.bytes as int) >= (lay.stages as int) * (lay.slot_stride as int)
            &&& (ar.bytes as int) >= (lay.epi_off as int) + (lay.n_blks as int) * 8192
            &&& (fb.bytes as int) >= (lay.stages as int) * 8
            &&& (eb.bytes as int) >= (lay.stages as int) * 8
            &&& !spans_overlap(fb.base as int, fb.bytes, eb.base as int, eb.bytes)
            &&& !spans_overlap(fb.base as int, fb.bytes, ar.base as int, ar.bytes)
            &&& !spans_overlap(eb.base as int, eb.bytes, ar.base as int, ar.bytes)
            &&& (lay.is_tma_epi() ==> {
                let ep = placement::general_binding(l, place, lay.epi_bar_region->Some_0)->Some_0;
                &&& ep.base % 8 == 0 && ep.bytes >= 8
                &&& !spans_overlap(ep.base as int, ep.bytes, fb.base as int, fb.bytes)
                &&& !spans_overlap(ep.base as int, ep.bytes, eb.base as int, eb.bytes)
                &&& !spans_overlap(ep.base as int, ep.bytes, ar.base as int, ar.bytes)
            })
            &&& (forall|si: nat|
                #![trigger pf_full_bar(l, place, lay, si)]
                #![trigger pf_empty_bar(l, place, lay, si)]
                #![trigger pf_slot_a(l, place, lay, si)]
                #![trigger pf_slot_b(l, place, lay, si)]
                si < lay.stages as nat ==> {
                    let fa = pf_full_bar(l, place, lay, si);
                    let ea = pf_empty_bar(l, place, lay, si);
                    let sa = pf_slot_a(l, place, lay, si);
                    let sb = pf_slot_b(l, place, lay, si);
                    &&& fb.base <= fa && fa + 8 <= fb.base + fb.bytes && fa % 8 == 0
                    &&& eb.base <= ea && ea + 8 <= eb.base + eb.bytes && ea % 8 == 0
                    &&& ar.base <= sa && sa + lay.a_bytes <= sb && sb + lay.b_bytes <= ar.base
                        + ar.bytes
                    &&& sa % 1024 == 0 && sb % 1024 == 0
                    &&& smem_span_bound(l, place, sa, lay.a_bytes as nat)
                    &&& smem_span_bound(l, place, sb, lay.b_bytes as nat)
                })
            &&& (forall|blk: nat|
                #![trigger pf_epi_blk(l, place, lay, blk)]
                blk < lay.n_blks as nat ==> {
                    let bx = pf_epi_blk(l, place, lay, blk);
                    &&& ar.base + (lay.stages as int) * (lay.slot_stride as int) <= bx
                    &&& bx + 8192 <= ar.base + ar.bytes
                    &&& bx % 1024 == 0
                    &&& smem_span_bound(l, place, bx, 8192)
                })
        }),
{
    reveal(PrefetchLayout::valid);
    reveal(placement::general_shared);
    let ds = l.shared_regions@;
    let ifull = choose|i: int|
        placement::names(ds, lay.full_region, i) && placement::region_bytes(l, ds[i]) >= (
        lay.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let iempty = choose|i: int|
        placement::names(ds, lay.empty_region, i) && placement::region_bytes(l, ds[i]) >= (
        lay.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let iarena = choose|i: int|
        placement::names(ds, lay.arena_region, i) && placement::region_bytes(l, ds[i]) >= (
        if lay.is_tma_epi() {
            (lay.epi_off as nat) + (lay.n_blks as nat) * 8192
        } else {
            (lay.stages as nat) * (lay.slot_stride as nat)
        }) && placement::region_bytes(l, ds[i]) <= 1048576 && (ds[i].align_bytes as int) % 1024
            == 0;
    let if2 = choose|i: int| placement::names(ds, lay.full_region, i);
    let ie2 = choose|i: int| placement::names(ds, lay.empty_region, i);
    let ia2 = choose|i: int| placement::names(ds, lay.arena_region, i);
    assert(ifull == if2 && iempty == ie2 && iarena == ia2) by {
        if ifull < if2 {
            assert(ds[ifull].region_id != ds[if2].region_id);
        } else if if2 < ifull {
            assert(ds[if2].region_id != ds[ifull].region_id);
        }
        if iempty < ie2 {
            assert(ds[iempty].region_id != ds[ie2].region_id);
        } else if ie2 < iempty {
            assert(ds[ie2].region_id != ds[iempty].region_id);
        }
        if iarena < ia2 {
            assert(ds[iarena].region_id != ds[ia2].region_id);
        } else if ia2 < iarena {
            assert(ds[ia2].region_id != ds[iarena].region_id);
        }
    }
    assert(ifull != iempty && ifull != iarena && iempty != iarena);
    assert(place.offsets[ifull] == place.offsets[ifull] && place.offsets[iempty]
        == place.offsets[iempty] && place.offsets[iarena] == place.offsets[iarena]);
    assert(lay.a_bytes > 0 && lay.slot_stride > 0 && lay.stages >= 2);
    assert((lay.stages as nat) * (lay.slot_stride as nat) > 0) by (nonlinear_arith)
        requires
            lay.stages >= 2 && lay.slot_stride > 0,
    ;
    assert(placement::region_bytes(l, ds[iarena]) > 0 && placement::region_bytes(l, ds[ifull]) > 0
        && placement::region_bytes(l, ds[iempty]) > 0);
    let fb = placement::general_binding(l, place, lay.full_region)->Some_0;
    let eb = placement::general_binding(l, place, lay.empty_region)->Some_0;
    let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
    assert(ar.base as int == (place.origin as int) + (place.offsets[iarena] as int)
        && fb.base as int == (place.origin as int) + (place.offsets[ifull] as int) && eb.base as int
        == (place.origin as int) + (place.offsets[iempty] as int) && ar.bytes
        == placement::region_bytes(l, ds[iarena]) && fb.bytes == placement::region_bytes(
        l,
        ds[ifull],
    ) && eb.bytes == placement::region_bytes(l, ds[iempty]));
    assert(ar.base % 1024 == 0 && fb.base % 8 == 0 && eb.base % 8 == 0) by {
        assert(placement::align_valid(ds[iarena].align_bytes));
        assert(placement::align_valid(ds[ifull].align_bytes));
        assert(placement::align_valid(ds[iempty].align_bytes));
        lemma_pf_align_div(ar.base as int, ds[iarena].align_bytes as int, 1024);
        lemma_pf_align_div(fb.base as int, ds[ifull].align_bytes as int, 8);
        lemma_pf_align_div(eb.base as int, ds[iempty].align_bytes as int, 8);
    }
    assert(!spans_overlap(fb.base as int, fb.bytes, eb.base as int, eb.bytes)) by {
        assert(place.offsets[ifull] + placement::region_bytes(l, ds[ifull]) <= place.offsets[iempty]
            || place.offsets[iempty] + placement::region_bytes(l, ds[iempty])
            <= place.offsets[ifull]);
    }
    assert(!spans_overlap(fb.base as int, fb.bytes, ar.base as int, ar.bytes)) by {
        assert(place.offsets[ifull] + placement::region_bytes(l, ds[ifull]) <= place.offsets[iarena]
            || place.offsets[iarena] + placement::region_bytes(l, ds[iarena])
            <= place.offsets[ifull]);
    }
    assert(!spans_overlap(eb.base as int, eb.bytes, ar.base as int, ar.bytes)) by {
        assert(place.offsets[iempty] + placement::region_bytes(l, ds[iempty])
            <= place.offsets[iarena] || place.offsets[iarena] + placement::region_bytes(
            l,
            ds[iarena],
        ) <= place.offsets[iempty]);
    }
    if lay.is_tma_epi() {
        let ep_id = lay.epi_bar_region->Some_0;
        let iep = choose|i: int|
            placement::names(ds, ep_id, i) && placement::region_bytes(l, ds[i]) >= 8
                && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
        let iep2 = choose|i: int| placement::names(ds, ep_id, i);
        assert(iep == iep2) by {
            if iep < iep2 {
                assert(ds[iep].region_id != ds[iep2].region_id);
            } else if iep2 < iep {
                assert(ds[iep2].region_id != ds[iep].region_id);
            }
        }
        assert(iep != ifull && iep != iempty && iep != iarena);
        assert(place.offsets[iep] == place.offsets[iep]);
        let ep = placement::general_binding(l, place, ep_id)->Some_0;
        assert(placement::region_bytes(l, ds[iep]) > 0);
        assert(ep.base as int == (place.origin as int) + (place.offsets[iep] as int));
        assert(placement::align_valid(ds[iep].align_bytes));
        lemma_pf_align_div(ep.base as int, ds[iep].align_bytes as int, 8);
        assert(!spans_overlap(ep.base as int, ep.bytes, fb.base as int, fb.bytes)) by {
            assert(place.offsets[iep] + placement::region_bytes(l, ds[iep]) <= place.offsets[ifull]
                || place.offsets[ifull] + placement::region_bytes(l, ds[ifull])
                <= place.offsets[iep]);
        }
        assert(!spans_overlap(ep.base as int, ep.bytes, eb.base as int, eb.bytes)) by {
            assert(place.offsets[iep] + placement::region_bytes(l, ds[iep]) <= place.offsets[iempty]
                || place.offsets[iempty] + placement::region_bytes(l, ds[iempty])
                <= place.offsets[iep]);
        }
        assert(!spans_overlap(ep.base as int, ep.bytes, ar.base as int, ar.bytes)) by {
            assert(place.offsets[iep] + placement::region_bytes(l, ds[iep]) <= place.offsets[iarena]
                || place.offsets[iarena] + placement::region_bytes(l, ds[iarena])
                <= place.offsets[iep]);
        }
    }
    lemma_pf_slot_epi_bounds(s, l, cs, place, lay);
}

} // verus!
