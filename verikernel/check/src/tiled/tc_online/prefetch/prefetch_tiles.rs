//! Swizzled `Xor128B` tile-loaded predicates, frame lemma, and WGMMA/LdMatrix
//! coordinate lookup lemmas for prefetched 2D BF16 contractions.
use super::prefetch_layout::*;
use super::v_transpose_addr::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Bundled read-only tile context for `pf_tile_*` frame and address lemmas.
pub ghost struct PfTileCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub ctx0: ThreadContext,
    pub lay: PrefetchLayout,
}

/// Tile-A SMEM content predicate for K-tile `k_tile` in slot `k_tile % lay.stages`.
#[verifier::opaque]
pub open spec fn pf_tile_a_loaded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    lay: PrefetchLayout,
    k_tile: nat,
    st: CtaState,
) -> bool {
    let si = k_tile % (lay.stages as nat);
    let base_a = pf_slot_a(l, place, lay, si);
    let m0 = (ctx0.coords.cta_y as int) * (lay.tile_m as int);
    let k0 = (k_tile as int) * 64;
    let halves = smem_halves(st.smem);
    forall|r: int, k: int|
        0 <= r < lay.tile_m as int && 0 <= k < 64 ==> {
            let phys = #[trigger] tma_swizzle_addr(base_a + (r * 64 + k) * 2, SwizzleKind::Xor128B);
            let bits = tensor_bits(inp, lay.lhs_buf as int, seq![m0 + r, k0 + k]);
            &&& halves.dom().contains(phys)
            &&& halves[phys] as int == bits
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(bits)),
            )
        }
}

/// Tile-B SMEM content predicate for K-tile `k_tile` in slot `k_tile % lay.stages`.
#[verifier::opaque]
pub open spec fn pf_tile_b_loaded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    lay: PrefetchLayout,
    k_tile: nat,
    st: CtaState,
) -> bool {
    let si = k_tile % (lay.stages as nat);
    let base_b = pf_slot_b(l, place, lay, si);
    let n0 = (ctx0.coords.cta_x as int) * (lay.tile_n as int);
    let k0 = (k_tile as int) * 64;
    let halves = smem_halves(st.smem);
    forall|c: int, k: int|
        0 <= c < lay.tile_n as int && 0 <= k < 64 ==> {
            let phys = #[trigger] tma_swizzle_addr(base_b + (c * 64 + k) * 2, SwizzleKind::Xor128B);
            let bits = tensor_bits(inp, lay.rhs_buf as int, seq![n0 + c, k0 + k]);
            &&& halves.dom().contains(phys)
            &&& halves[phys] as int == bits
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(bits)),
            )
        }
}

/// Trivial frame lemma when `post.smem == pre.smem && post.smem_ideal == pre.smem_ideal`.
pub proof fn lemma_pf_tiles_eq_smem(tc: PfTileCtx, k_tile: nat, pre: CtaState, post: CtaState)
    requires
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
    ensures
        pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, post)
            == pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, pre),
        pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, post)
            == pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, pre),
{
    reveal(pf_tile_a_loaded);
    reveal(pf_tile_b_loaded);
}

/// Frame lemma for `pf_tile_a_loaded` when SMEM on slot A is preserved.
pub proof fn lemma_pf_tile_a_frame(tc: PfTileCtx, k_tile: nat, pre: CtaState, post: CtaState)
    requires
        tc.lay.tile_k == 64 && tc.lay.stages >= 2,
        tc.lay.a_bytes == 128 * tc.lay.tile_m,
        pf_slot_a(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) >= 0,
        pf_slot_a(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) % 1024 == 0,
        forall|x: int|
            pf_slot_a(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) <= x < pf_slot_a(
                &tc.l,
                tc.place,
                tc.lay,
                k_tile % (tc.lay.stages as nat),
            ) + (tc.lay.a_bytes as int) ==> post.smem.get(x) == pre.smem.get(x)
                && post.smem_ideal.get(x) == pre.smem_ideal.get(x),
    ensures
        pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, pre)
            ==> pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, post),
{
    hide(tma_swizzle_addr);
    let lay = tc.lay;
    let si = k_tile % (lay.stages as nat);
    let ba = pf_slot_a(&tc.l, tc.place, lay, si);
    if pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, lay, k_tile, pre) {
        reveal(pf_tile_a_loaded);
        assert forall|r: int, k: int| 0 <= r < lay.tile_m as int && 0 <= k < 64 implies {
            let phys = #[trigger] tma_swizzle_addr(ba + (r * 64 + k) * 2, SwizzleKind::Xor128B);
            let bits = tensor_bits(
                &tc.inp,
                lay.lhs_buf as int,
                seq![
                    (tc.ctx0.coords.cta_y as int) * (lay.tile_m as int) + r,
                    (k_tile as int) * 64 + k,
                ],
            );
            smem_halves(post.smem).dom().contains(phys) && smem_halves(post.smem)[phys] as int
                == bits && smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(bits)),
            )
        } by {
            let c0 = 8 * (k / 8);
            lemma_swizzle_row_in_range(SwizzleKind::Xor128B, ba, lay.tile_m as int, 64, r, c0);
            let lin0 = ba + (r * 64 + c0) * 2;
            lemma_swizzle_intra16(SwizzleKind::Xor128B, lin0, 2 * (k % 8));
            let phys = tma_swizzle_addr(ba + (r * 64 + k) * 2, SwizzleKind::Xor128B);
            assert(ba <= phys && phys + 2 <= ba + (lay.a_bytes as int));
            assert(post.smem.get(phys) == pre.smem.get(phys));
            assert(post.smem.get(phys + 1) == pre.smem.get(phys + 1));
            assert(post.smem_ideal.get(phys) == pre.smem_ideal.get(phys));
        }
    }
}

/// Frame lemma for `pf_tile_b_loaded` when SMEM on slot B is preserved.
pub proof fn lemma_pf_tile_b_frame(tc: PfTileCtx, k_tile: nat, pre: CtaState, post: CtaState)
    requires
        tc.lay.tile_k == 64 && tc.lay.stages >= 2,
        tc.lay.b_bytes == 128 * tc.lay.tile_n,
        pf_slot_b(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) >= 0,
        pf_slot_b(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) % 1024 == 0,
        forall|x: int|
            pf_slot_b(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) <= x < pf_slot_b(
                &tc.l,
                tc.place,
                tc.lay,
                k_tile % (tc.lay.stages as nat),
            ) + (tc.lay.b_bytes as int) ==> post.smem.get(x) == pre.smem.get(x)
                && post.smem_ideal.get(x) == pre.smem_ideal.get(x),
    ensures
        pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, pre)
            ==> pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, post),
{
    hide(tma_swizzle_addr);
    let lay = tc.lay;
    let si = k_tile % (lay.stages as nat);
    let bb = pf_slot_b(&tc.l, tc.place, lay, si);
    if pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, lay, k_tile, pre) {
        reveal(pf_tile_b_loaded);
        assert forall|c: int, k: int| 0 <= c < lay.tile_n as int && 0 <= k < 64 implies {
            let phys = #[trigger] tma_swizzle_addr(bb + (c * 64 + k) * 2, SwizzleKind::Xor128B);
            let bits = tensor_bits(
                &tc.inp,
                lay.rhs_buf as int,
                seq![
                    (tc.ctx0.coords.cta_x as int) * (lay.tile_n as int) + c,
                    (k_tile as int) * 64 + k,
                ],
            );
            smem_halves(post.smem).dom().contains(phys) && smem_halves(post.smem)[phys] as int
                == bits && smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(bits)),
            )
        } by {
            let c0 = 8 * (k / 8);
            lemma_swizzle_row_in_range(SwizzleKind::Xor128B, bb, lay.tile_n as int, 64, c, c0);
            let lin0 = bb + (c * 64 + c0) * 2;
            lemma_swizzle_intra16(SwizzleKind::Xor128B, lin0, 2 * (k % 8));
            let phys = tma_swizzle_addr(bb + (c * 64 + k) * 2, SwizzleKind::Xor128B);
            assert(bb <= phys && phys + 2 <= bb + (lay.b_bytes as int));
            assert(post.smem.get(phys) == pre.smem.get(phys));
            assert(post.smem.get(phys + 1) == pre.smem.get(phys + 1));
            assert(post.smem_ideal.get(phys) == pre.smem_ideal.get(phys));
        }
    }
}

/// Frame lemma for `pf_tile_a_loaded` and `pf_tile_b_loaded` when SMEM on the slot is preserved.
pub proof fn lemma_pf_tiles_frame(tc: PfTileCtx, k_tile: nat, pre: CtaState, post: CtaState)
    requires
        tc.lay.tile_k == 64 && tc.lay.stages >= 2,
        tc.lay.a_bytes == 128 * tc.lay.tile_m && tc.lay.b_bytes == 128 * tc.lay.tile_n,
        pf_slot_a(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) >= 0,
        pf_slot_a(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) % 1024 == 0,
        pf_slot_b(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) >= 0,
        pf_slot_b(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) % 1024 == 0,
        forall|x: int|
            pf_slot_a(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) <= x < pf_slot_a(
                &tc.l,
                tc.place,
                tc.lay,
                k_tile % (tc.lay.stages as nat),
            ) + (tc.lay.a_bytes as int) ==> post.smem.get(x) == pre.smem.get(x)
                && post.smem_ideal.get(x) == pre.smem_ideal.get(x),
        forall|x: int|
            pf_slot_b(&tc.l, tc.place, tc.lay, k_tile % (tc.lay.stages as nat)) <= x < pf_slot_b(
                &tc.l,
                tc.place,
                tc.lay,
                k_tile % (tc.lay.stages as nat),
            ) + (tc.lay.b_bytes as int) ==> post.smem.get(x) == pre.smem.get(x)
                && post.smem_ideal.get(x) == pre.smem_ideal.get(x),
    ensures
        pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, pre)
            ==> pf_tile_a_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, post),
        pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, pre)
            ==> pf_tile_b_loaded(&tc.s, &tc.l, &tc.inp, tc.place, tc.ctx0, tc.lay, k_tile, post),
{
    lemma_pf_tile_a_frame(tc, k_tile, pre, post);
    lemma_pf_tile_b_frame(tc, k_tile, pre, post);
}

/// Bridges `general_wgmma_half_addr` on a `Xor128B` descriptor at `ks in 0..4` to `tma_swizzle_addr`.
pub proof fn lemma_pf_wgmma_half_addr(
    l: &CoreLaunch,
    place: Placement,
    lay: PrefetchLayout,
    tile_base: int,
    rows: int,
    ks_row_k: (int, int, int),
)
    requires
        placement::general_binding(l, place, lay.arena_region) is Some,
        ({
            let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
            &&& ar.base % 1024 == 0 && ar.base <= tile_base
            &&& tile_base % 1024 == 0
            &&& rows >= 8 && rows <= 256 && rows % 8 == 0
            &&& tile_base + rows * 128 <= ar.base + ar.bytes
        }),
        0 <= ks_row_k.0 < 4 && 0 <= ks_row_k.1 < rows && 0 <= ks_row_k.2 < 16,
    ensures
        ({
            let (ks, r, k) = ks_row_k;
            let desc = encode_general_wgmma_desc(
                tile_base + 32 * ks,
                16,
                1024,
                SwizzleKind::Xor128B,
            );
            let phys = tma_swizzle_addr(
                tile_base + (r * 64 + 16 * ks + k) * 2,
                SwizzleKind::Xor128B,
            );
            &&& general_wgmma_half_addr(l, place, desc, rows, r, k) == phys
            &&& tile_base <= phys && phys + 2 <= tile_base + rows * 128
        }),
{
    hide(tma_swizzle_addr);
    let (ks, r, k) = ks_row_k;
    let ar = placement::general_binding(l, place, lay.arena_region)->Some_0;
    lemma_general_wgmma_row_swizzled(
        l,
        place,
        lay.arena_region,
        ar,
        tile_base,
        32 * ks,
        SwizzleKind::Xor128B,
        rows,
        r,
        k,
    );
    let c0 = 16 * ks + 8 * (k / 8);
    lemma_swizzle_row_in_range(SwizzleKind::Xor128B, tile_base, rows, 64, r, c0);
    let lin0 = tile_base + (r * 64 + c0) * 2;
    assert(lin0 + 2 * (k % 8) == tile_base + (r * 64 + 16 * ks + k) * 2);
    lemma_swizzle_intra16(SwizzleKind::Xor128B, lin0, 2 * (k % 8));
}

} // verus!
