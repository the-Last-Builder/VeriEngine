//! Shared-memory maps written by a matrix store.
use super::cta_wgmma_vt_model::*;
use crate::model_proofs::warp_matrix::matrix as wm_proofs;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_store_maps(
    env: VtWarpEnv,
    pre: CtaState,
    gw: int,
    rid: u32,
    args: ([Reg32; 4], Reg32, Seq<int>),
) -> (out: (Map<int, int>, Map<int, (Storage, Cut)>, Map<int, nat>))
    requires
        placement::general_binding(&env.l, env.place, rid) is Some,
        warp_mat::valid_rows(
            placement::general_binding(&env.l, env.place, rid)->Some_0,
            env.warp_state(pre, gw),
            args.1,
        ),
        warp_mat::disjoint_rows(args.2),
        args.2 == warp_mat::rows(env.warp_state(pre, gw), args.1),
        forall|l: int, i: int, h: int|
            0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==> #[trigger] pre.packed_regs[32 * gw
                + l].dom().contains((args.0[i].id, h)),
    ensures
        ({
            let r = args.2;
            let fp = warp_mat::footprint(r);
            let next_halves = warp_mat::stored(
                env.warp_state(pre, gw),
                smem_halves(pre.smem),
                r,
                args.0,
                true,
            );
            &&& (forall|a: int| #[trigger]
                fp.contains(a) ==> out.0.get(a) == Some((next_halves[a] % 256) as int) && out.0.get(
                    a + 1,
                ) == Some((next_halves[a] / 256) as int))
            &&& (forall|lane: int, i: int, h: int|
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] warp_mat::matrix_addr(r, true, lane, i, h);
                    &&& out.1.get(ma) == Some(
                        (Storage::Bf16, pre.packed_regs[32 * gw + lane][(args.0[i].id, h)]),
                    )
                    &&& out.1.get(ma + 1) is None
                    &&& out.2.get(ma) == Some((32 * gw + lane) as nat)
                    &&& out.2.get(ma + 1) == Some((32 * gw + lane) as nat)
                })
            &&& (forall|a: int|
                #![trigger out.0.get(a)]
                #![trigger out.1.get(a)]
                !fp.contains(a) && !fp.contains(a - 1) ==> out.0.get(a) == pre.smem.get(a)
                    && out.1.get(a) == pre.smem_ideal.get(a) && out.2.get(a)
                    == pre.smem_unpublished_generic.get(a))
        }),
{
    hide(smem_halves);
    hide(warp_mat::matrix_slot);
    hide(warp_mat::matrix_coord);
    hide(warp_mat::matrix_addr);
    hide(warp_mat::stored);
    let range = placement::general_binding(&env.l, env.place, rid)->Some_0;
    let leader = 32 * gw;
    let w_ws = env.warp_state(pre, gw);
    let r = args.2;
    let fp = warp_mat::footprint(r);
    let wb = fp.union(fp.map(|a: int| a + 1));
    let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r, args.0, true);
    let prov = |a: int| choose|p: int| 0 <= p < 32 && warp_mat::in_row(r, p, a);
    let slot_at = |a: int| warp_mat::matrix_slot(true, prov(a), (a - r[prov(a)]) / 2);
    let next_smem = Map::new(
        pre.smem.dom().union(wb),
        |a: int|
            if fp.contains(a) {
                (next_halves[a] % 256) as int
            } else if fp.contains(a - 1) {
                (next_halves[a - 1] / 256) as int
            } else {
                pre.smem[a]
            },
    );
    let next_ideal = Map::new(
        pre.smem_ideal.dom().difference(fp.map(|a: int| a + 1)).union(fp),
        |a: int|
            if fp.contains(a) {
                let (lane, i, h) = slot_at(a);
                (Storage::Bf16, pre.packed_regs[leader + lane][(args.0[i].id, h)])
            } else {
                pre.smem_ideal[a]
            },
    );
    let next_unpub = Map::new(
        pre.smem_unpublished_generic.dom().union(wb),
        |a: int|
            if fp.contains(a) {
                (leader + slot_at(a).0) as nat
            } else if fp.contains(a - 1) {
                (leader + slot_at(a - 1).0) as nat
            } else {
                pre.smem_unpublished_generic[a]
            },
    );
    assert forall|a: int| #[trigger] fp.contains(a) implies a % 2 == 0 && !fp.contains(a + 1)
        && !fp.contains(a - 1) by {
        let p = prov(a);
        assert(r[p] % 16 == 0 && (a - r[p]) % 2 == 0);
        if fp.contains(a + 1) {
            let q = prov(a + 1);
            assert(r[q] % 16 == 0 && ((a + 1) - r[q]) % 2 == 0);
        }
        if fp.contains(a - 1) {
            let q = prov(a - 1);
            assert(r[q] % 16 == 0 && ((a - 1) - r[q]) % 2 == 0);
        }
    }
    assert forall|a: int| #[trigger] fp.contains(a) implies next_smem.get(a) == Some(
        (next_halves[a] % 256) as int,
    ) && next_smem.get(a + 1) == Some((next_halves[a] / 256) as int) by {
        assert(wb.contains(a) && fp.map(|x: int| x + 1).contains(a + 1) && wb.contains(a + 1));
    }
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(r, true, lane, i, h);
        &&& pre.packed_regs[leader + lane].dom().contains((args.0[i].id, h))
        &&& next_ideal.get(ma) == Some(
            (Storage::Bf16, pre.packed_regs[leader + lane][(args.0[i].id, h)]),
        )
        &&& next_ideal.get(ma + 1) is None
        &&& next_unpub.get(ma) == Some((leader + lane) as nat)
        &&& next_unpub.get(ma + 1) == Some((leader + lane) as nat)
    } by {
        wm_proofs::lemma_matrix_coord(range, w_ws, args.1, true, lane, i, h);
        let (p, col) = warp_mat::matrix_coord(true, lane, i, h);
        let ma = warp_mat::matrix_addr(r, true, lane, i, h);
        wm_proofs::unique_provider(r, p, ma);
        assert(prov(ma) == p && (ma - r[p]) / 2 == col && slot_at(ma) == (lane, i, h));
        assert(fp.contains(ma) && fp.map(|x: int| x + 1).contains(ma + 1) && wb.contains(ma)
            && wb.contains(ma + 1));
    }
    assert forall|a: int| !fp.contains(a) && !fp.contains(a - 1) implies (#[trigger] next_smem.get(
        a,
    )) == pre.smem.get(a) && next_ideal.get(a) == pre.smem_ideal.get(a) && next_unpub.get(a)
        == pre.smem_unpublished_generic.get(a) by {
        assert(!wb.contains(a) && !fp.map(|x: int| x + 1).contains(a));
    }
    (next_smem, next_ideal, next_unpub)
}

} // verus!
