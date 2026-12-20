//! Static layout, slot geometry, disjointness, and TMA box coordinate lemmas
//! for multi-stage (`S >= 2`) `MbarrierRing` + `SharedArena` + swizzled TMA pipelines.
use super::sym_val::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CoreLaunch, CoreParamKind, SwizzleKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Static layout of a multi-stage (`stages >= 2`) producer/consumer TMA ring.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RingLayout {
    pub num_threads: u32,
    pub stages: u32,
    pub full_region: u32,
    pub empty_region: u32,
    pub arena_region: u32,
    pub slot_stride: u32,
    pub a_off: u32,
    pub a_bytes: u32,
    pub a_map_id: u32,
    pub a_param_id: u32,
    pub swizzle_a: SwizzleKind,
    pub b_off: u32,
    pub b_bytes: u32,
    pub b_map_id: u32,
    pub b_param_id: u32,
    pub swizzle_b: SwizzleKind,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub batch_dim: Option<(GridAxis, DimSource)>,
    pub m_axis: GridAxis,
    pub n_axis: GridAxis,
    pub lhs_buf: u32,
    pub rhs_buf: u32,
    pub out_buf: u32,
}

impl RingLayout {
    pub open spec fn valid(&self, s: &OpSpec, l: &CoreLaunch, cs: &ContractionSpec) -> bool {
        let is_3d = self.batch_dim is Some;
        let rank: int = if is_3d {
            3
        } else {
            2
        };
        &&& cs.valid(s)
        &&& self.lhs_buf == cs.lhs_buf && self.rhs_buf == cs.rhs_buf && self.out_buf == cs.out_buf
        &&& cs.batch_dims@.len() == (if is_3d {
            1nat
        } else {
            0nat
        })
        &&& match self.batch_dim {
            None => true,
            Some((_, bd)) => bd == cs.batch_dims@[0],
        }
        &&& 32 <= self.num_threads <= 128 && self.num_threads % 32 == 0
        &&& block_threads(l) == self.num_threads as nat
        &&& 2 <= self.stages <= 16
        &&& self.full_region != self.empty_region
        &&& self.full_region != self.arena_region
        &&& self.empty_region != self.arena_region
        &&& (exists|i: int|
            placement::names(l.shared_regions@, self.full_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (self.stages as nat) * 8 && l.shared_regions@[i].align_bytes >= 8
                && l.shared_regions@[i].align_bytes % 8 == 0)
        &&& (exists|i: int|
            placement::names(l.shared_regions@, self.empty_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (self.stages as nat) * 8 && l.shared_regions@[i].align_bytes >= 8
                && l.shared_regions@[i].align_bytes % 8 == 0)
        &&& (exists|i: int|
            placement::names(l.shared_regions@, self.arena_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (self.stages as nat) * (self.slot_stride as nat) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) <= 1048576 && (l.shared_regions@[i].align_bytes as int) % 128 == 0 && (
            l.shared_regions@[i].align_bytes as int) % tma_base_align(self.swizzle_a) == 0 && (
            l.shared_regions@[i].align_bytes as int) % tma_base_align(self.swizzle_b) == 0)
        &&& !matches!(self.swizzle_a, SwizzleKind::Pad16B)
        &&& !matches!(self.swizzle_b, SwizzleKind::Pad16B)
        &&& (self.slot_stride as int) % 128 == 0
        &&& (self.slot_stride as int) % tma_base_align(self.swizzle_a) == 0
        &&& (self.slot_stride as int) % tma_base_align(self.swizzle_b) == 0
        &&& (self.a_off as int) % tma_base_align(self.swizzle_a) == 0
        &&& (self.b_off as int) % tma_base_align(self.swizzle_b) == 0
        &&& self.tile_m >= 8 && self.tile_n >= 8 && self.tile_k >= 16 && self.tile_k % 16 == 0
        &&& self.tile_m <= 64 && self.tile_n <= 64 && self.tile_k <= 64
        &&& (self.a_bytes as int) == 2 * (self.tile_m as int) * (self.tile_k as int)
        &&& (self.b_bytes as int) == 2 * (self.tile_n as int) * (self.tile_k as int)
        &&& (self.a_bytes as int) + (self.b_bytes as int) <= 1048575
        &&& (self.a_off as int) + (self.a_bytes as int) <= (self.b_off as int)
        &&& (self.b_off as int) + (self.b_bytes as int) <= (self.slot_stride as int)
        &&& tma_box_row_bytes_valid(self.swizzle_a, 2 * (self.tile_k as int))
        &&& tma_box_row_bytes_valid(self.swizzle_b, 2 * (self.tile_k as int))
        &&& (self.a_map_id as int) < l.tensor_maps@.len()
        &&& (self.b_map_id as int) < l.tensor_maps@.len()
        &&& (self.a_param_id as int) < l.params@.len()
        &&& (self.b_param_id as int) < l.params@.len()
        &&& l.params@[self.a_param_id as int].kind == (CoreParamKind::TensorMap {
            map_id: self.a_map_id,
        })
        &&& l.params@[self.b_param_id as int].kind == (CoreParamKind::TensorMap {
            map_id: self.b_map_id,
        })
        &&& ({
            let ma = l.tensor_maps@[self.a_map_id as int];
            let mb = l.tensor_maps@[self.b_map_id as int];
            &&& ma.buf_id == self.lhs_buf && ma.swizzle == self.swizzle_a
            &&& ma.box_dims@.len() == rank && ma.elem_strides@.len() == rank
            &&& ma.box_dims@[0] == self.tile_k && ma.box_dims@[1] == self.tile_m
            &&& (is_3d ==> ma.box_dims@[2] == 1)
            &&& (forall|d: int| 0 <= d < rank ==> ma.elem_strides@[d] == 1)
            &&& mb.buf_id == self.rhs_buf && mb.swizzle == self.swizzle_b
            &&& mb.box_dims@.len() == rank && mb.elem_strides@.len() == rank
            &&& mb.box_dims@[0] == self.tile_k && mb.box_dims@[1] == self.tile_n
            &&& (is_3d ==> mb.box_dims@[2] == 1)
            &&& (forall|d: int| 0 <= d < rank ==> mb.elem_strides@[d] == 1)
        })
    }
}

/// Number of completed iterations `0 <= j < k_col` that mapped to ring slot `s`.
pub open spec fn slot_laps_done(k_col: nat, stages: nat, s: nat) -> nat {
    if k_col > s && stages > 0 {
        1 + ((k_col - 1 - s) as nat) / stages
    } else {
        0
    }
}

pub open spec fn full_bar_addr(l: &CoreLaunch, place: Placement, rl: RingLayout, s: nat) -> int {
    region_base_addr(l, place, rl.full_region)->Some_0 + (s as int) * 8
}

pub open spec fn empty_bar_addr(l: &CoreLaunch, place: Placement, rl: RingLayout, s: nat) -> int {
    region_base_addr(l, place, rl.empty_region)->Some_0 + (s as int) * 8
}

pub open spec fn slot_a_addr(l: &CoreLaunch, place: Placement, rl: RingLayout, s: nat) -> int {
    region_base_addr(l, place, rl.arena_region)->Some_0 + (s as int) * (rl.slot_stride as int) + (
    rl.a_off as int)
}

pub open spec fn slot_b_addr(l: &CoreLaunch, place: Placement, rl: RingLayout, s: nat) -> int {
    region_base_addr(l, place, rl.arena_region)->Some_0 + (s as int) * (rl.slot_stride as int) + (
    rl.b_off as int)
}

pub open spec fn lhs_global_pos(
    ctx: ThreadContext,
    rl: RingLayout,
    k_iter: nat,
    row: int,
    kk: int,
) -> Shape {
    let m0 = rl.m_axis.eval(ctx) * (rl.tile_m as int) + row;
    let k0 = (k_iter as int) * (rl.tile_k as int) + kk;
    match rl.batch_dim {
        None => seq![m0, k0],
        Some((ba, _)) => seq![ba.eval(ctx), m0, k0],
    }
}

pub open spec fn rhs_global_pos(
    ctx: ThreadContext,
    rl: RingLayout,
    k_iter: nat,
    col: int,
    kk: int,
) -> Shape {
    let n0 = rl.n_axis.eval(ctx) * (rl.tile_n as int) + col;
    let k0 = (k_iter as int) * (rl.tile_k as int) + kk;
    match rl.batch_dim {
        None => seq![n0, k0],
        Some((ba, _)) => seq![ba.eval(ctx), n0, k0],
    }
}

/// Tile A (`[tile_m, tile_k]` BF16) is loaded in shared memory for iteration `k_iter`
/// and synchronized with `(full[k_iter % S], k_iter / S)`.
pub open spec fn tile_a_loaded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    k_iter: nat,
    st: CtaState,
) -> bool {
    let slot = k_iter % (rl.stages as nat);
    let lap = k_iter / (rl.stages as nat);
    let base_a = slot_a_addr(l, place, rl, slot);
    let mb = full_bar_addr(l, place, rl, slot);
    &&& (forall|a: int|
        base_a <= a < base_a + (rl.a_bytes as int) ==> {
            &&& #[trigger] st.smem.dom().contains(a)
            &&& !st.smem_unpublished_generic.dom().contains(a)
            &&& !st.smem_last_write.dom().contains(a)
            &&& !st.smem_last_reads.dom().contains(a)
            &&& st.smem_tma_sync.get(a) == Some((mb, lap))
        })
    &&& (forall|row: int, kk: int|
        0 <= row < rl.tile_m as int && 0 <= kk < rl.tile_k as int ==> {
            let pos = lhs_global_pos(ctx, rl, k_iter, row, kk);
            let ga = cell_address(s, inp, ctx, rl.lhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                base_a + (row * (rl.tile_k as int) + kk) * 2,
                rl.swizzle_a,
            );
            &&& base_a <= phys && phys + 2 <= base_a + (rl.a_bytes as int)
            &&& phys % 2 == 0
            &&& st.smem.get(phys) == Some(mem[ga])
            &&& st.smem.get(phys + 1) == Some(mem[ga + 1])
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
            )
        })
}

/// Tile B (`[tile_n, tile_k]` BF16) is loaded in shared memory for iteration `k_iter`
/// and synchronized with `(full[k_iter % S], k_iter / S)`.
pub open spec fn tile_b_loaded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    k_iter: nat,
    st: CtaState,
) -> bool {
    let slot = k_iter % (rl.stages as nat);
    let lap = k_iter / (rl.stages as nat);
    let base_b = slot_b_addr(l, place, rl, slot);
    let mb = full_bar_addr(l, place, rl, slot);
    &&& (forall|a: int|
        base_b <= a < base_b + (rl.b_bytes as int) ==> {
            &&& #[trigger] st.smem.dom().contains(a)
            &&& !st.smem_unpublished_generic.dom().contains(a)
            &&& !st.smem_last_write.dom().contains(a)
            &&& !st.smem_last_reads.dom().contains(a)
            &&& st.smem_tma_sync.get(a) == Some((mb, lap))
        })
    &&& (forall|col: int, kk: int|
        0 <= col < rl.tile_n as int && 0 <= kk < rl.tile_k as int ==> {
            let pos = rhs_global_pos(ctx, rl, k_iter, col, kk);
            let ga = cell_address(s, inp, ctx, rl.rhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                base_b + (col * (rl.tile_k as int) + kk) * 2,
                rl.swizzle_b,
            );
            &&& base_b <= phys && phys + 2 <= base_b + (rl.b_bytes as int)
            &&& phys % 2 == 0
            &&& st.smem.get(phys) == Some(mem[ga])
            &&& st.smem.get(phys + 1) == Some(mem[ga + 1])
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
            )
        })
}

/// Producer TMA state for the active slot `k_col % stages`.
/// `a_state`, `b_state` in `{0: not issued, 1: in pending_loads, 2: completed}`.
pub ghost struct TmaActive {
    pub waited_empty: bool,
    pub a_state: nat,
    pub b_state: nat,
    pub expect_done: bool,
}

pub open spec fn tma_active_idle() -> TmaActive {
    TmaActive { waited_empty: false, a_state: 0, b_state: 0, expect_done: false }
}

pub open spec fn tma_active_done(ta: TmaActive) -> bool {
    ta.waited_empty && ta.a_state == 2 && ta.b_state == 2 && ta.expect_done
}

pub proof fn lemma_slot_laps_step(k: nat, stgs: nat, si: nat)
    requires
        stgs >= 2,
        si < stgs,
    ensures
        si == k % stgs ==> slot_laps_done(k, stgs, si) == k / stgs && slot_laps_done(
            k + 1,
            stgs,
            si,
        ) == k / stgs + 1,
        si != k % stgs ==> slot_laps_done(k + 1, stgs, si) == slot_laps_done(k, stgs, si),
{
    let q = (k / stgs) as int;
    let r = (k % stgs) as int;
    lemma_fundamental_div_mod(k as int, stgs as int);
    lemma_mod_bound(k as int, stgs as int);
    assert(q * (stgs as int) == (stgs as int) * q) by (nonlinear_arith);
    if si == k % stgs {
        if k == si {
            lemma_small_mod(si, stgs);
            lemma_fundamental_div_mod_converse(k as int, stgs as int, 0, si as int);
            assert(q == 0);
        } else {
            assert(q >= 1) by {
                assert(k as int == q * (stgs as int) + (si as int));
                if q == 0 {
                    assert(0int * (stgs as int) == 0);
                    assert(k as int == si as int);
                }
            }
            assert(k > si) by (nonlinear_arith)
                requires
                    k as int == q * (stgs as int) + (si as int),
                    q >= 1 && stgs >= 2,
            ;
            assert((k as int) - 1 - (si as int) == (q - 1) * (stgs as int) + (stgs as int) - 1)
                by (nonlinear_arith)
                requires
                    k as int == q * (stgs as int) + (si as int),
                    q >= 1,
            ;
            lemma_fundamental_div_mod_converse(
                (k as int) - 1 - (si as int),
                stgs as int,
                q - 1,
                (stgs as int) - 1,
            );
            assert(((k + 1) as int) - 1 - (si as int) == q * (stgs as int) + 0);
            lemma_fundamental_div_mod_converse(
                ((k + 1) as int) - 1 - (si as int),
                stgs as int,
                q,
                0,
            );
        }
    } else if k < si {
        assert(k + 1 <= si);
    } else {
        assert(k > si) by {
            if k == si {
                lemma_small_mod(si, stgs);
            }
        }
        let diff = (k as int) - 1 - (si as int);
        let qd = diff / (stgs as int);
        let rd = diff % (stgs as int);
        lemma_fundamental_div_mod(diff, stgs as int);
        lemma_mod_bound(diff, stgs as int);
        assert(rd + 1 < stgs as int) by {
            if rd + 1 == stgs as int {
                assert((k as int) - (si as int) == (qd + 1) * (stgs as int)) by (nonlinear_arith)
                    requires
                        diff == qd * (stgs as int) + rd,
                        diff == (k as int) - 1 - (si as int),
                        rd + 1 == stgs as int,
                ;
                lemma_fundamental_div_mod_converse(k as int, stgs as int, qd + 1, si as int);
                assert(false);
            }
        }
        assert(((k + 1) as int) - 1 - (si as int) == qd * (stgs as int) + (rd + 1));
        lemma_fundamental_div_mod_converse(
            ((k + 1) as int) - 1 - (si as int),
            stgs as int,
            qd,
            rd + 1,
        );
    }
}

pub proof fn lemma_ring_regions_disjoint(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    rl: RingLayout,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
    ensures
        placement::general_binding(l, place, rl.full_region) is Some,
        placement::general_binding(l, place, rl.empty_region) is Some,
        placement::general_binding(l, place, rl.arena_region) is Some,
        ({
            let rf = placement::general_binding(l, place, rl.full_region)->Some_0;
            let re = placement::general_binding(l, place, rl.empty_region)->Some_0;
            let ra = placement::general_binding(l, place, rl.arena_region)->Some_0;
            &&& (rf.base as int) % 8 == 0 && (rf.bytes as int) >= (rl.stages as int) * 8
            &&& (re.base as int) % 8 == 0 && (re.bytes as int) >= (rl.stages as int) * 8
            &&& (ra.base as int) % 128 == 0
            &&& (ra.base as int) % tma_base_align(rl.swizzle_a) == 0
            &&& (ra.base as int) % tma_base_align(rl.swizzle_b) == 0
            &&& (ra.bytes as int) >= (rl.stages as int) * (rl.slot_stride as int)
            &&& (ra.bytes as int) <= 1048576
            &&& (rf.base + rf.bytes <= re.base || re.base + re.bytes <= rf.base)
            &&& (rf.base + rf.bytes <= ra.base || ra.base + ra.bytes <= rf.base)
            &&& (re.base + re.bytes <= ra.base || ra.base + ra.bytes <= re.base)
        }),
{
    reveal(placement::general_shared);
    let ds = l.shared_regions@;
    let i_f = choose|i: int|
        placement::names(ds, rl.full_region, i) && placement::region_bytes(l, ds[i]) >= (
        rl.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let i_e = choose|i: int|
        placement::names(ds, rl.empty_region, i) && placement::region_bytes(l, ds[i]) >= (
        rl.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let i_a = choose|i: int|
        placement::names(ds, rl.arena_region, i) && placement::region_bytes(l, ds[i]) >= (
        rl.stages as nat) * (rl.slot_stride as nat) && placement::region_bytes(l, ds[i]) <= 1048576
            && (ds[i].align_bytes as int) % 128 == 0 && (ds[i].align_bytes as int) % tma_base_align(
            rl.swizzle_a,
        ) == 0 && (ds[i].align_bytes as int) % tma_base_align(rl.swizzle_b) == 0;
    let i_f2 = choose|i: int| placement::names(ds, rl.full_region, i);
    let i_e2 = choose|i: int| placement::names(ds, rl.empty_region, i);
    let i_a2 = choose|i: int| placement::names(ds, rl.arena_region, i);
    assert(i_f == i_f2) by {
        if i_f < i_f2 {
            assert(ds[i_f].region_id != ds[i_f2].region_id);
        } else if i_f2 < i_f {
            assert(ds[i_f2].region_id != ds[i_f].region_id);
        }
    }
    assert(i_e == i_e2) by {
        if i_e < i_e2 {
            assert(ds[i_e].region_id != ds[i_e2].region_id);
        } else if i_e2 < i_e {
            assert(ds[i_e2].region_id != ds[i_e].region_id);
        }
    }
    assert(i_a == i_a2) by {
        if i_a < i_a2 {
            assert(ds[i_a].region_id != ds[i_a2].region_id);
        } else if i_a2 < i_a {
            assert(ds[i_a2].region_id != ds[i_a].region_id);
        }
    }
    assert(i_f != i_e && i_f != i_a && i_e != i_a);
    let _ = place.offsets[i_f];
    let _ = place.offsets[i_e];
    let _ = place.offsets[i_a];
    assert(ds[i_f].align_bytes >= 8 && ds[i_e].align_bytes >= 8 && ds[i_a].align_bytes >= 128) by {
        assert(ds[i_a].align_bytes > 0);
        if (ds[i_a].align_bytes as int) < 128 {
            lemma_small_mod(ds[i_a].align_bytes as nat, 128nat);
        }
    }
    assert(placement::region_bytes(l, ds[i_a]) > 0) by (nonlinear_arith)
        requires
            rl.stages >= 2,
            rl.slot_stride >= rl.a_bytes + rl.b_bytes,
            rl.a_bytes == 2 * rl.tile_m * rl.tile_k,
            rl.tile_m >= 8 && rl.tile_k >= 16,
            placement::region_bytes(l, ds[i_a]) >= (rl.stages as nat) * (rl.slot_stride as nat),
    ;
    let rf = placement::general_binding(l, place, rl.full_region)->Some_0;
    let re = placement::general_binding(l, place, rl.empty_region)->Some_0;
    let ra = placement::general_binding(l, place, rl.arena_region)->Some_0;
    assert((rf.base as int) % 8 == 0) by {
        let a = ds[i_f].align_bytes as int;
        let qa = a / 8;
        let qb = (rf.base as int) / a;
        lemma_fundamental_div_mod(a, 8);
        lemma_fundamental_div_mod(rf.base as int, a);
        assert(rf.base as int == (qb * qa) * 8) by (nonlinear_arith)
            requires
                rf.base as int == qb * a,
                a == qa * 8,
        ;
        lemma_mod_multiples_basic(qb * qa, 8);
    }
    assert((re.base as int) % 8 == 0) by {
        let a = ds[i_e].align_bytes as int;
        let qa = a / 8;
        let qb = (re.base as int) / a;
        lemma_fundamental_div_mod(a, 8);
        lemma_fundamental_div_mod(re.base as int, a);
        assert(re.base as int == (qb * qa) * 8) by (nonlinear_arith)
            requires
                re.base as int == qb * a,
                a == qa * 8,
        ;
        lemma_mod_multiples_basic(qb * qa, 8);
    }
    assert((ra.base as int) % 128 == 0 && (ra.base as int) % tma_base_align(rl.swizzle_a) == 0 && (
    ra.base as int) % tma_base_align(rl.swizzle_b) == 0) by {
        let a = ds[i_a].align_bytes as int;
        let qb = (ra.base as int) / a;
        lemma_fundamental_div_mod(ra.base as int, a);
        let q128 = a / 128;
        lemma_fundamental_div_mod(a, 128);
        assert(ra.base as int == (qb * q128) * 128) by (nonlinear_arith)
            requires
                ra.base as int == qb * a,
                a == q128 * 128,
        ;
        lemma_mod_multiples_basic(qb * q128, 128);
        let aa = tma_base_align(rl.swizzle_a);
        let qa = a / aa;
        lemma_fundamental_div_mod(a, aa);
        assert(ra.base as int == (qb * qa) * aa) by (nonlinear_arith)
            requires
                ra.base as int == qb * a,
                a == qa * aa,
        ;
        lemma_mod_multiples_basic(qb * qa, aa);
        let ab = tma_base_align(rl.swizzle_b);
        let qb2 = a / ab;
        lemma_fundamental_div_mod(a, ab);
        assert(ra.base as int == (qb * qb2) * ab) by (nonlinear_arith)
            requires
                ra.base as int == qb * a,
                a == qb2 * ab,
        ;
        lemma_mod_multiples_basic(qb * qb2, ab);
    }
}

/// Prove all TMA slot addresses are aligned to `tma_base_align` and disjoint across slots and A/B.
pub proof fn lemma_slot_spans_disjoint(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    rl: RingLayout,
    s1: nat,
    s2: nat,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        s1 < rl.stages as nat,
        s2 < rl.stages as nat,
    ensures
        ({
            let ra = placement::general_binding(l, place, rl.arena_region)->Some_0;
            let a1 = slot_a_addr(l, place, rl, s1);
            let b1 = slot_b_addr(l, place, rl, s1);
            let a2 = slot_a_addr(l, place, rl, s2);
            let b2 = slot_b_addr(l, place, rl, s2);
            &&& ra.base <= a1 && a1 + rl.a_bytes <= b1 && b1 + rl.b_bytes <= ra.base + ra.bytes
            &&& a1 % tma_base_align(rl.swizzle_a) == 0 && a1 % (tma_swizzle_align(
                rl.swizzle_a,
            ) as int) == 0
            &&& b1 % tma_base_align(rl.swizzle_b) == 0 && b1 % (tma_swizzle_align(
                rl.swizzle_b,
            ) as int) == 0
            &&& !spans_overlap(a1, rl.a_bytes as nat, b1, rl.b_bytes as nat)
            &&& (s1 != s2 ==> !spans_overlap(a1, rl.a_bytes as nat, a2, rl.a_bytes as nat)
                && !spans_overlap(a1, rl.a_bytes as nat, b2, rl.b_bytes as nat) && !spans_overlap(
                b1,
                rl.b_bytes as nat,
                a2,
                rl.a_bytes as nat,
            ) && !spans_overlap(b1, rl.b_bytes as nat, b2, rl.b_bytes as nat))
        }),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let ra = placement::general_binding(l, place, rl.arena_region)->Some_0;
    let ss = rl.slot_stride as int;
    assert((s1 as int) * ss + ss <= (rl.stages as int) * ss) by (nonlinear_arith)
        requires
            0 <= s1 < rl.stages,
            ss >= 0,
    ;
    if s1 != s2 {
        if s1 < s2 {
            assert((s1 as int) * ss + ss <= (s2 as int) * ss) by (nonlinear_arith)
                requires
                    0 <= s1 < s2,
                    ss >= 0,
            ;
        } else {
            assert((s2 as int) * ss + ss <= (s1 as int) * ss) by (nonlinear_arith)
                requires
                    0 <= s2 < s1,
                    ss >= 0,
            ;
        }
    }
    let a1 = slot_a_addr(l, place, rl, s1);
    let b1 = slot_b_addr(l, place, rl, s1);
    let aa = tma_base_align(rl.swizzle_a);
    let ab = tma_base_align(rl.swizzle_b);
    let q_ra_a = (ra.base as int) / aa;
    let q_ss_a = ss / aa;
    let q_ao_a = (rl.a_off as int) / aa;
    lemma_fundamental_div_mod(ra.base as int, aa);
    lemma_fundamental_div_mod(ss, aa);
    lemma_fundamental_div_mod(rl.a_off as int, aa);
    assert(a1 == (q_ra_a + (s1 as int) * q_ss_a + q_ao_a) * aa) by (nonlinear_arith)
        requires
            a1 == (ra.base as int) + (s1 as int) * ss + (rl.a_off as int),
            ra.base as int == q_ra_a * aa,
            ss == q_ss_a * aa,
            rl.a_off as int == q_ao_a * aa,
    ;
    lemma_mod_multiples_basic(q_ra_a + (s1 as int) * q_ss_a + q_ao_a, aa);
    let q_ra_b = (ra.base as int) / ab;
    let q_ss_b = ss / ab;
    let q_bo_b = (rl.b_off as int) / ab;
    lemma_fundamental_div_mod(ra.base as int, ab);
    lemma_fundamental_div_mod(ss, ab);
    lemma_fundamental_div_mod(rl.b_off as int, ab);
    assert(b1 == (q_ra_b + (s1 as int) * q_ss_b + q_bo_b) * ab) by (nonlinear_arith)
        requires
            b1 == (ra.base as int) + (s1 as int) * ss + (rl.b_off as int),
            ra.base as int == q_ra_b * ab,
            ss == q_ss_b * ab,
            rl.b_off as int == q_bo_b * ab,
    ;
    lemma_mod_multiples_basic(q_ra_b + (s1 as int) * q_ss_b + q_bo_b, ab);
    lemma_tma_tile_swizzle_match(rl.swizzle_a, a1, 0, 0, rl.tile_m as int, 2 * (rl.tile_k as int));
    lemma_tma_tile_swizzle_match(rl.swizzle_b, b1, 0, 0, rl.tile_n as int, 2 * (rl.tile_k as int));
}

/// Prove TMA byte counts for a valid `RingLayout` lie strictly inside `(0, 524288]`.
pub proof fn lemma_ring_bytes_bound(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    rl: RingLayout,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
    ensures
        0 < rl.a_bytes as int,
        0 < rl.b_bytes as int,
        (rl.a_bytes as int) + (rl.b_bytes as int) <= rl.slot_stride as int,
        (rl.slot_stride as int) <= 524288,
        (rl.a_bytes as int) + (rl.b_bytes as int) <= 524288,
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let ra = placement::general_binding(l, place, rl.arena_region)->Some_0;
    assert(0 < rl.a_bytes as int && 0 < rl.b_bytes as int) by (nonlinear_arith)
        requires
            rl.tile_m >= 8 && rl.tile_n >= 8 && rl.tile_k >= 16,
            rl.a_bytes as int == 2 * (rl.tile_m as int) * (rl.tile_k as int),
            rl.b_bytes as int == 2 * (rl.tile_n as int) * (rl.tile_k as int),
    ;
    assert((rl.slot_stride as int) <= 524288) by (nonlinear_arith)
        requires
            rl.stages >= 2,
            (rl.stages as int) * (rl.slot_stride as int) <= ra.bytes as int,
            (ra.bytes as int) <= 1048576,
    ;
}

/// Prove ring barrier addresses `full[s1]`, `empty[s2]`, `full[s2]`, `empty[s1]` are distinct.
pub proof fn lemma_ring_bar_addrs_distinct(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    rl: RingLayout,
    s1: nat,
    s2: nat,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        s1 < rl.stages as nat,
        s2 < rl.stages as nat,
    ensures
        full_bar_addr(l, place, rl, s1) != empty_bar_addr(l, place, rl, s2),
        s1 != s2 ==> full_bar_addr(l, place, rl, s1) != full_bar_addr(l, place, rl, s2)
            && empty_bar_addr(l, place, rl, s1) != empty_bar_addr(l, place, rl, s2),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let rf = placement::general_binding(l, place, rl.full_region)->Some_0;
    let re = placement::general_binding(l, place, rl.empty_region)->Some_0;
    assert((rf.base as int) <= full_bar_addr(l, place, rl, s1) && full_bar_addr(l, place, rl, s1)
        + 8 <= (rf.base as int) + (rf.bytes as int));
    assert((re.base as int) <= empty_bar_addr(l, place, rl, s2) && empty_bar_addr(l, place, rl, s2)
        + 8 <= (re.base as int) + (re.bytes as int));
}

/// Exact row-major coordinate identity for 2D `[rows, tile_k]` and 3D `[1, rows, tile_k]`
/// unit-stride TMA boxes.
pub proof fn lemma_tma_box_2d_3d(
    is_3d: bool,
    rows: u32,
    tile_k: u32,
    batch_c: int,
    row_c: int,
    k_c: int,
    row: int,
    kk: int,
)
    requires
        rows >= 1 && tile_k >= 1,
        0 <= row < rows as int,
        0 <= kk < tile_k as int,
    ensures
        ({
            let box_dims = if is_3d {
                seq![tile_k, rows, 1u32]
            } else {
                seq![tile_k, rows]
            };
            let strides = if is_3d {
                seq![1u32, 1u32, 1u32]
            } else {
                seq![1u32, 1u32]
            };
            let coords = if is_3d {
                seq![k_c, row_c, batch_c]
            } else {
                seq![k_c, row_c]
            };
            let ei = row * (tile_k as int) + kk;
            &&& tma_box_elements(box_dims, strides) == (rows as nat) * (tile_k as nat)
            &&& tma_box_bytes(Storage::Bf16, box_dims, strides) == 2 * (rows as nat) * (
            tile_k as nat)
            &&& 0 <= ei < tma_box_elements(box_dims, strides) as int
            &&& tma_global_pos(box_dims, strides, coords, ei) == if is_3d {
                seq![batch_c, row_c + row, k_c + kk]
            } else {
                seq![row_c + row, k_c + kk]
            }
        }),
{
    let box_dims = if is_3d {
        seq![tile_k, rows, 1u32]
    } else {
        seq![tile_k, rows]
    };
    let strides = if is_3d {
        seq![1u32, 1u32, 1u32]
    } else {
        seq![1u32, 1u32]
    };
    let coords = if is_3d {
        seq![k_c, row_c, batch_c]
    } else {
        seq![k_c, row_c]
    };
    let sh = tma_tile_shape(box_dims, strides);
    let ei = row * (tile_k as int) + kk;
    assert(0 <= ei < (rows as int) * (tile_k as int)) by (nonlinear_arith)
        requires
            0 <= row < rows as int,
            0 <= kk < tile_k as int,
            ei == row * (tile_k as int) + kk,
    ;
    lemma_fundamental_div_mod_converse(ei, tile_k as int, row, kk);
    assert(tma_axis_count(tile_k, 1u32) == tile_k as nat);
    assert(tma_axis_count(rows, 1u32) == rows as nat);
    assert(tma_axis_count(1u32, 1u32) == 1nat);
    if !is_3d {
        assert(sh =~= seq![rows as int, tile_k as int]);
        reveal_with_fuel(size, 4);
        let sh1 = sh.skip(1);
        assert(sh1 =~= seq![tile_k as int]);
        assert(sh1.skip(1) =~= Seq::<int>::empty());
        assert(sh.skip(2) =~= Seq::<int>::empty());
        assert(size(sh1.skip(1)) == 1nat);
        assert((tile_k as nat) * 1nat == tile_k as nat) by (nonlinear_arith);
        assert(size(sh1) == tile_k as nat);
        assert(size(sh.skip(2)) == 1nat);
        assert(size(sh) == (rows as nat) * (tile_k as nat));
        assert(tma_box_bytes(Storage::Bf16, box_dims, strides) == 2 * (rows as nat) * (
        tile_k as nat)) by (nonlinear_arith)
            requires
                tma_box_elements(box_dims, strides) == (rows as nat) * (tile_k as nat),
                tma_box_bytes(Storage::Bf16, box_dims, strides) == tma_box_elements(
                    box_dims,
                    strides,
                ) * 2nat,
        ;
        lemma_small_mod(row as nat, rows as nat);
        assert(ei / (tile_k as int) == row);
        assert(ei % (tile_k as int) == kk);
        assert((ei / 1int) % (tile_k as int) == kk);
        assert(coord(sh, ei)[0] == row && coord(sh, ei)[1] == kk);
        let gp = tma_global_pos(box_dims, strides, coords, ei);
        assert(gp.len() == 2 && gp[0] == row_c + row * 1 && gp[1] == k_c + kk * 1);
        assert(gp =~= seq![row_c + row, k_c + kk]);
    } else {
        assert(sh =~= seq![1int, rows as int, tile_k as int]);
        reveal_with_fuel(size, 5);
        let sh1 = sh.skip(1);
        assert(sh1 =~= seq![rows as int, tile_k as int]);
        assert(sh1.skip(1) =~= seq![tile_k as int]);
        assert(sh1.skip(1).skip(1) =~= Seq::<int>::empty());
        assert(sh.skip(2) =~= seq![tile_k as int]);
        assert(sh.skip(3) =~= Seq::<int>::empty());
        assert(size(sh1.skip(1).skip(1)) == 1nat);
        assert(size(sh1.skip(1)) == tile_k as nat);
        assert(size(sh.skip(2)) == tile_k as nat);
        assert(size(sh.skip(3)) == 1nat);
        assert(size(sh1) == (rows as nat) * (tile_k as nat));
        assert(1nat * ((rows as nat) * (tile_k as nat)) == (rows as nat) * (tile_k as nat))
            by (nonlinear_arith);
        assert(size(sh) == (rows as nat) * (tile_k as nat));
        assert(tma_box_bytes(Storage::Bf16, box_dims, strides) == 2 * (rows as nat) * (
        tile_k as nat)) by (nonlinear_arith)
            requires
                tma_box_elements(box_dims, strides) == (rows as nat) * (tile_k as nat),
                tma_box_bytes(Storage::Bf16, box_dims, strides) == tma_box_elements(
                    box_dims,
                    strides,
                ) * 2nat,
        ;
        lemma_small_mod(ei as nat, ((rows as int) * (tile_k as int)) as nat);
        lemma_fundamental_div_mod_converse(ei, ((rows as int) * (tile_k as int)), 0, ei);
        lemma_small_mod(row as nat, rows as nat);
        assert(ei / (tile_k as int) == row && ei % (tile_k as int) == kk);
        assert((ei / 1int) % (tile_k as int) == kk);
        assert(coord(sh, ei)[0] == 0int && coord(sh, ei)[1] == row && coord(sh, ei)[2] == kk);
        let gp = tma_global_pos(box_dims, strides, coords, ei);
        assert(gp.len() == 3 && gp[0] == batch_c + 0int * 1 && gp[1] == row_c + row * 1 && gp[2]
            == k_c + kk * 1);
        assert(gp =~= seq![batch_c, row_c + row, k_c + kk]);
    }
}

/// Frame lemma for `tile_a_loaded` and `tile_b_loaded` when shared-memory fields are unchanged.
pub proof fn lemma_tile_loaded_frame(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    k_iter: nat,
    pre: CtaState,
    post: CtaState,
)
    requires
        post.smem == pre.smem,
        post.smem_ideal == pre.smem_ideal,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_write == pre.smem_last_write,
        post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync,
    ensures
        tile_a_loaded(s, l, inp, place, ctx0, mem, rl, k_iter, pre) ==> tile_a_loaded(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            k_iter,
            post,
        ),
        tile_b_loaded(s, l, inp, place, ctx0, mem, rl, k_iter, pre) ==> tile_b_loaded(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            k_iter,
            post,
        ),
{
}

} // verus!
