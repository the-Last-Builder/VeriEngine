//! A shared base defines an address, not a packed word. Keep the symbol
//! relative in every lane and specialize it only at the reached physical step.
use super::fragments::{conversion, values};
use super::*;
use crate::scalar::address::shared;
use crate::scalar::float::packed::*;
use verikernel_model::fragments::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::warp::{
    self,
    rounds::{self, words, WarpState},
};
use verimath_check::graph::formula::*;

verus! {

spec fn written(
    l: &CoreLaunch,
    a: &State,
    b: &State,
    row: Seq<Option<[Float; 2]>>,
    next: Seq<Option<[Float; 2]>>,
    dst: Reg32,
    region: u32,
) -> bool {
    &&& shared::base_write(l, &a.addr, &b.addr, dst, region)
    &&& b.h_count == a.h_count
    &&& b.bank == a.bank && b.writes == a.writes && b.values == a.values
    &&& dst.id < row.len()
    &&& next == row.update(dst.id as int, None)
}

pub(super) closed spec fn transfer(
    l: &CoreLaunch,
    before: Seq<State>,
    after: Seq<State>,
    bank: Seq<Vec<Option<[Float; 2]>>>,
    next: Seq<Vec<Option<[Float; 2]>>>,
    inst: KernelInst,
) -> bool {
    &&& before.len() == 32 && after.len() == 32 && bank.len() == 32 && next.len() == 32
    &&& inst matches KernelInst::SmemBase { dst_r, region_id } && {
        forall|i: int|
            #![trigger after[i]]
            0 <= i < 32 ==> written(l, &before[i], &after[i], bank[i]@, next[i]@, dst_r, region_id)
    }
}

/// A failed lane invalidates the replay; no caller consumes a partial update.
pub(super) fn advance(
    l: &CoreLaunch,
    lanes: &mut Vec<State>,
    pairs: &mut Vec<Vec<Option<[Float; 2]>>>,
    inst: &KernelInst,
) -> (ok: bool)
    ensures
        ok ==> transfer(l, old(lanes)@, final(lanes)@, old(pairs)@, final(pairs)@, *inst),
        ok ==> final(lanes)@.len() == 32 && final(pairs)@.len() == 32,
{
    let KernelInst::SmemBase { dst_r, region_id } = inst else { return false };
    if lanes.len() != 32 || pairs.len() != 32 {
        return false;
    }
    let ghost before = lanes@;
    let ghost bank = pairs@;
    let mut k = 0usize;
    while k < 32
        invariant
            k <= 32,
            before.len() == 32 && bank.len() == 32,
            lanes@.len() == 32 && pairs@.len() == 32,
            forall|i: int| #![trigger lanes@[i]] k <= i < 32 ==> lanes@[i] == before[i],
            forall|i: int| #![trigger pairs@[i]] k <= i < 32 ==> pairs@[i] == bank[i],
            forall|i: int|
                #![trigger lanes@[i]]
                0 <= i < k ==> written(
                    l,
                    &before[i],
                    &lanes@[i],
                    bank[i]@,
                    pairs@[i]@,
                    *dst_r,
                    *region_id,
                ),
        decreases 32 - k,
    {
        if !shared::install_base(l, &mut lanes[k].addr, *dst_r, *region_id)
            || !conversion::clear_lane(&mut pairs[k], *dst_r) {
            return false;
        }
        k += 1;
    }
    true
}

/// Derive readiness from the successful writes, without requiring the caller
/// to supply either a declaration index or an expected physical address.
pub(super) proof fn lemma_step(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    views: Seq<words::Packed>,
    before: Seq<State>,
    after: Seq<State>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    inst: KernelInst,
) -> (post: WarpState)
    requires
        transfer(l, before, after, bank@, next@, inst),
        placement::admissible(l, p),
        rounds::participants(contexts),
        contexts[0].target_arch == l.target_arch,
        warp::warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst { inst }),
        values::represents(bank, pre, views, old_at(s, inp)),
        forall|i: int|
            #![trigger before[i]]
            0 <= i < 32 ==> {
                &&& address::placed(s, l, p, &before[i].addr, contexts[i], pre.threads[i])
                &&& before[i].represents(
                    s,
                    inp,
                    contexts[i],
                    pre.threads[i],
                    pre.ideals[i],
                    pre.traces[i],
                )
            },
    ensures
        placement::smem_base_step(l, p, lines, contexts, pre) == Some(post),
        rounds::full(post),
        post.ideals == pre.ideals && post.traces == pre.traces,
        after.len() == 32 && next.len() == 32,
        values::represents(next, post, words::advance(lines, pre, views), old_at(s, inp)),
        forall|i: int|
            0 <= i < 32 ==> {
                let t = #[trigger] post.threads[i];
                &&& t.pc == pre.threads[0].pc + 1
                &&& spec_state_well_formed(t)
                &&& address::placed(s, l, p, &after[i].addr, contexts[i], t)
                &&& after[i].represents(s, inp, contexts[i], t, post.ideals[i], post.traces[i])
            },
{
    hide(placement::smem_base_step);
    hide(placement::binding);
    hide(placement::admissible);
    hide(coverage::tracking);
    hide(image::represented);
    hide(bf16_models);
    let (dst, region) = match inst {
        KernelInst::SmemBase { dst_r, region_id } => (dst_r, region_id),
        _ => return pre,
    };
    let base = placement::binding(l, p, region)->Some_0.base as int;
    assert forall|i: int| 0 <= i < 32 implies {
        let a = #[trigger] pre.threads[i];
        &&& dst.id < a.r.len()
        &&& address::placed(s, l, p, &after[i].addr, contexts[i], spec_set_r(a, dst.id, base))
    } by {
        shared::lemma_base(
            s,
            l,
            p,
            &before[i].addr,
            &after[i].addr,
            contexts[i],
            pre.threads[i],
            dst,
            region,
        );
    }
    let j = shared::lemma_base(
        s,
        l,
        p,
        &before[0].addr,
        &after[0].addr,
        contexts[0],
        pre.threads[0],
        dst,
        region,
    );
    let post = crate::model_proofs::launch_placement::placement::lemma_smem_base(
        l,
        p,
        lines,
        contexts,
        pre,
        j,
        dst,
    );
    let updated = words::advance(lines, pre, views);
    assert(updated.len() == 32);
    assert forall|i: int| 0 <= i < 32 implies {
        let t = #[trigger] post.threads[i];
        let row = next[i]@;
        &&& t.pc == pre.threads[0].pc + 1
        &&& spec_state_well_formed(t)
        &&& address::placed(s, l, p, &after[i].addr, contexts[i], t)
        &&& after[i].represents(s, inp, contexts[i], t, post.ideals[i], post.traces[i])
        &&& row.len() == t.r.len()
        &&& forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                t,
                updated[i],
                id,
                row[id as int]->Some_0,
                old_at(s, inp),
            )
    } by {
        let a = pre.threads[i];
        let t = post.threads[i];
        assert(a.pc == pre.threads[0].pc);
        address::lemma_frame(s, &after[i].addr, contexts[i], spec_set_r(a, dst.id, base), t);
        registers::lemma_frame(
            before[i].bank@,
            old_at(s, inp),
            a,
            pre.ideals[i],
            t,
            post.ideals[i],
        );
        image::lemma_frame(
            s,
            inp,
            contexts[i],
            a,
            pre.ideals[i],
            t,
            post.ideals[i],
            before[i].writes@,
            before[i].values@,
        );
        let row = next[i]@;
        assert(updated[i] == views[i].remove((dst.id, 0)).remove((dst.id, 1)));
        assert forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
            t,
            updated[i],
            id,
            row[id as int]->Some_0,
            old_at(s, inp),
        ) by {
            assert(id != dst.id);
            assert(row[id as int] == bank[i]@[id as int]);
            assert(t.r[id as int] == a.r[id as int]);
            let x = row[id as int]->Some_0;
            assert(values::pair(a, views[i], id, x, old_at(s, inp)));
            let word = t.r[id as int]->Some_0 as u32;
            assert(t.r[id as int] == Some(word as int));
            assert forall|h: int|
                #![trigger updated[i].dom().contains((id, h))]
                #![trigger x[h]]
                0 <= h < 2 implies {
                let key = (id, h);
                &&& updated[i].dom().contains(key)
                &&& bf16_models(x[h], old_at(s, inp), bf16_half(word, h), updated[i][key])
            } by {
                assert(bf16_models(x[h], old_at(s, inp), bf16_half(word, h), views[i][(id, h)]));
            }
        }
    }
    post
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;
    use verikernel_model::launch::{CoreSharedDecl, SharedElemKind, TargetArch};

    fn launch() -> CoreLaunch {
        let decl = |region_id, name: u8| CoreSharedDecl {
            region_id,
            name: vec![name],
            align_bytes: 16,
            elem_bytes: 1,
            count: 16,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        };
        CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm90,
            block: [32, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 32,
            dynamic_smem_bytes: 0,
            max_smem_limit: 32,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![decl(91, b'x'), decl(7, b'y')],
        }
    }

    fn lanes(n: u32) -> Vec<State> {
        (0..32)
            .map(|_| State {
                h_count: 0,
                addr: address::empty(n, 0, 0),
                bank: Vec::new(),
                writes: Vec::new(),
                values: Vec::new(),
            })
            .collect()
    }

    fn base(id: u32, region_id: u32) -> KernelInst {
        KernelInst::SmemBase {
            dst_r: Reg32 { id },
            region_id,
        }
    }

    #[test]
    fn sparse_symbol_retires_only_the_destination_pair_in_every_lane() {
        let l = launch();
        let dst = Reg32 { id: 257 };
        let mut warp = lanes(258);
        let mut pairs = vec![vec![None; 258]; 32];
        let x = immediate(1.0f32.to_bits()).unwrap();
        let pair = values::cast_pair(l.target_arch, x, x).unwrap();
        for (lane, row) in warp.iter_mut().zip(&mut pairs) {
            for r in [Reg32 { id: 1 }, dst] {
                assert!(shared::install_packed(&mut lane.addr, r));
                row[r.id as usize] = Some(pair);
            }
        }
        for region in [7, 91] {
            assert!(advance(&l, &mut warp, &mut pairs, &base(dst.id, region)));
            for (lane, row) in warp.iter().zip(&pairs) {
                assert_eq!(shared::relative(&l, &lane.addr, dst, 1), Some((region, 0)));
                assert!(row[dst.id as usize].is_none());
                assert!(row[1].is_some());
            }
        }
    }

    #[test]
    fn missing_or_malformed_symbol_and_wrong_instruction_stop_replay() {
        let mut l = launch();
        let mut warp = lanes(1);
        let mut pairs = vec![vec![None]; 32];
        assert!(!advance(&l, &mut warp, &mut pairs, &base(0, 1)));
        assert!(!advance(&l, &mut warp, &mut pairs, &base(u32::MAX, 7)));
        let mov = KernelInst::MovU32 {
            dst_r: Reg32 { id: 0 },
            src_u32: U32Operand::Imm { val: 7 },
        };
        assert!(!advance(&l, &mut warp, &mut pairs, &mov));
        l.shared_regions[1].align_bytes = 8;
        assert!(!advance(&l, &mut warp, &mut pairs, &base(0, 7)));
    }

    #[test]
    fn incomplete_warp_or_short_final_bank_stops_replay() {
        let l = launch();
        let inst = base(0, 7);
        let mut warp = lanes(1);
        let mut pairs = vec![vec![None]; 32];
        pairs[31].clear();
        assert!(!advance(&l, &mut warp, &mut pairs, &inst));
        pairs.pop();
        assert!(!advance(&l, &mut warp, &mut pairs, &inst));
        pairs.push(vec![None]);
        warp[31].addr = address::empty(0, 0, 0);
        assert!(!advance(&l, &mut warp, &mut pairs, &inst));
        warp.pop();
        assert!(!advance(&l, &mut warp, &mut pairs, &inst));
    }
}
