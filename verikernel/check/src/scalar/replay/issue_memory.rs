//! Issue the reached matrix instruction and publish its exact shared event.
use super::{
    address,
    banks::Warp,
    epochs,
    fragments::{
        shared::{events, Key, Shared},
        values,
    },
    matrix, service, Float, Prepared, State, Stop,
};
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{
    grid::joint,
    grouped::{barrier::*, publication::*, realization::*, work},
};
use verikernel_model::warp::{matrix::values::MatrixValues, rounds::*};
use verimath_check::graph::formula::*;
use verimath_model::opspec::semantics::InputState;
use vstd::prelude::*;

verus! {

pub(super) open spec fn transfer(
    k: &Prepared,
    a: &Warp,
    d: &Warp,
    before: &Shared,
    after: &Shared,
    epoch: usize,
    keys: Seq<Key>,
) -> bool {
    let line = k.module.lines@[a.pc as int];
    &&& a.pc < k.module.lines.len() && placement::matrix::address(line) is Some
    &&& d.pc == a.pc + 1 && d.steps == a.steps + 1 && d.coords == a.coords
    &&& a.lanes.len() == 32 && a.pairs.len() == 32 && d.lanes.len() == 32 && d.pairs.len() == 32
    &&& before.valid() && after.valid()
    &&& exists|bank: &[Vec<Option<[Float; 2]>>], next: &[Vec<Option<[Float; 2]>>]| #[trigger]
        bank@ == a.pairs@ && #[trigger] next@ == d.pairs@ && matrix::transfer(
            &k.launch,
            a.lanes@,
            d.lanes@,
            bank,
            next,
            before,
            after,
            epoch,
            line->Inst_inst,
            keys,
        )
}

pub(super) fn advance(k: &Prepared, a: &mut Warp, shared: &mut Shared, epoch: usize) -> (out:
    Result<Vec<Key>, Stop>)
    requires
        old(shared).valid(),
    ensures
        final(shared).valid(),
        out is Ok ==> transfer(k, old(a), final(a), old(shared), final(shared), epoch, out->Ok_0@),
        out is Ok ==> (placement::matrix::address(k.module.lines@[old(a).pc as int]) matches Some(
            addr,
        ) && super::fragments::providers::collected(&k.launch, old(a).lanes@, addr, out->Ok_0@)),
{
    let pc = a.pc;
    if pc >= k.module.lines.len() || a.lanes.len() != 32 || a.pairs.len() != 32 {
        return Err(Stop::Control { pc });
    }
    let FlatPtxLine::Inst {
        inst: inst @ (KernelInst::StMatrixX4B16 { .. }
        | KernelInst::LdMatrixX4B16 { .. }),
    } = &k.module.lines[pc] else { return Err(Stop::Unsupported { pc }) };
    if a.steps == usize::MAX {
        return Err(Stop::Budget { pc, steps: a.steps });
    }
    assert(placement::matrix::address(k.module.lines@[pc as int]) is Some);
    assert(k.module.lines@[pc as int]->Inst_inst == *inst);
    let src = a.pairs.as_slice();
    let ghost bank = src;
    let Some(keys) = matrix::advance(
        &k.launch,
        &mut a.lanes,
        &mut a.pairs,
        shared,
        epoch,
        inst,
    ) else {
        return Err(Stop::Memory { pc });
    };
    let next = a.pairs.as_slice();
    proof {
        assert(matrix::transfer(
            &k.launch,
            old(a).lanes@,
            a.lanes@,
            bank,
            next,
            old(shared),
            shared,
            epoch,
            *inst,
            keys@,
        ));
    }
    assert(bank@ == old(a).pairs@ && next@ == a.pairs@);
    a.pc += 1;
    a.steps += 1;
    Ok(keys)
}

pub(super) proof fn lemma_step(
    k: &Prepared,
    b: Cta,
    front: int,
    g: int,
    a: &Warp,
    d: &Warp,
    before: &Shared,
    after: &Shared,
    inp: &InputState,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    epoch: usize,
    end: Option<Option<nat>>,
    z: Live,
    keys: Seq<Key>,
) -> (t: Live)
    requires
        transfer(k, a, d, before, after, epoch, keys),
        b.lines == k.module.lines@,
        0 <= front <= g < b.warps,
        placement::admissible(&k.launch, p),
        execute(&k.launch, p, b, q, s) == Some(z),
        service::fresh(z),
        epochs::frontier(b, z.xs, epoch as nat, front, end),
        participants(joint::members(b.contexts, g)),
        joint::members(b.contexts, g)[0].target_arch == k.launch.target_arch,
        a.ready(
            &k.contract,
            inp,
            &k.launch,
            p,
            joint::members(b.contexts, g),
            z.xs[g].group.warp,
            z.views[g],
        ),
        a.steps == z.xs[g].group.round,
        events::represents(&k.launch, p, before.view(), z.seen, epoch, old_at(&k.contract, inp)),
    ensures
        execute(&k.launch, p, b, q, s.push(g)) == Some(t),
        service(&k.launch, p, b, q, z, g) == Some(t),
        service::fresh(t),
        ({
            let i = (g, z.xs[g].group.round);
            &&& t.seen.dom().contains(i)
            &&& matrix::effect(&k.launch, p, b.lines[a.pc as int], keys, t.seen[i])
        }),
        epochs::frontier(b, t.xs, epoch as nat, front, end),
        events::represents(&k.launch, p, after.view(), t.seen, epoch, old_at(&k.contract, inp)),
        forall|h: int|
            0 <= h < b.warps && h != g ==> (#[trigger] t.xs[h]) == z.xs[h] && (
            #[trigger] t.views[h]) == z.views[h],
        d.ready(
            &k.contract,
            inp,
            &k.launch,
            p,
            joint::members(b.contexts, g),
            t.xs[g].group.warp,
            t.views[g],
        ),
        d.steps == t.xs[g].group.round,
{
    hide(execute);
    hide(placement::admissible);
    hide(placement::matrix::step);
    hide(events::represents);
    hide(values::represents);
    hide(State::represents);
    hide(address::placed);
    hide(spec_state_well_formed);
    hide(bits);
    hide(ideals);
    hide(footprint_at);
    hide(clear);
    hide(record);
    let n = epoch as nat;
    epochs::lemma_peer(b, z.xs, n, front, end, g);
    let x = z.xs[g];
    let w = x.group.warp;
    let inst = k.module.lines@[a.pc as int]->Inst_inst;
    let (bank, next) = choose|bank: &[Vec<Option<[Float; 2]>>], next: &[Vec<Option<[Float; 2]>>]|
     #[trigger]
        bank@ == a.pairs@ && #[trigger] next@ == d.pairs@ && matrix::transfer(
            &k.launch,
            a.lanes@,
            d.lanes@,
            bank,
            next,
            before,
            after,
            epoch,
            inst,
            keys,
        );
    let v = MatrixValues { packed: z.views[g], shared: ideals(z.seen, n) };
    assert(w.threads[0].pc == a.pc);
    assert(at_work(b, g, x));
    let r = matrix::lemma_step(
        &k.contract,
        inp,
        &k.launch,
        p,
        b.lines,
        joint::members(b.contexts, g),
        w,
        v,
        a.lanes@,
        d.lanes@,
        bank,
        next,
        before,
        after,
        z.seen,
        (g, x.group.round),
        epoch,
        inst,
        keys,
    );
    let y = work::Reply {
        warp: r.physical.warp,
        packed: r.values.packed,
        event: Some(record(n, r.physical, r.values.shared)),
    };
    assert forall|other: &[Vec<Option<[Float; 2]>>]| #[trigger] other@ == d.pairs@ implies other
        == next by {
        assert(other =~= next);
    }
    let c = joint::members(b.contexts, g);
    assert forall|i: int| 0 <= i < 32 implies #[trigger] d.coords@[i] == c[i].coords by {
        assert(a.pc == w.threads[i].pc);
    }
    assert(y.packed.len() == 32) by {
        reveal(values::represents);
        assert(values::represents(next, y.warp, y.packed, old_at(&k.contract, inp)));
    }
    assert(d.ready(&k.contract, inp, &k.launch, p, c, y.warp, y.packed));
    service::lemma_work(b, &k.launch, p, q, s, n, front, g, end, z, y)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::TargetArch;

    #[test]
    fn refuses_bad_fetch_exhaustion_and_uninitialized_matrix() {
        let (s, l) = inputs(TargetArch::Sm90a);
        let p = program(vec![KernelInst::LoadParamU64 {
            dst_rd: Reg64 { id: 0 },
            param_id: 1,
        }]);
        let mut k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        k.launch.block[0] = 32;
        let mut a = Warp::new(&k, 0).unwrap();
        let mut shared = Shared::empty();
        a.pc = k.module.lines.len();
        assert_eq!(
            advance(&k, &mut a, &mut shared, 0),
            Err(Stop::Control {
                pc: k.module.lines.len()
            })
        );
        a.pc = 0;
        assert_eq!(
            advance(&k, &mut a, &mut shared, 0),
            Err(Stop::Unsupported { pc: 0 })
        );
        k.module.lines[0] = FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 {
                addr_r: Reg32 { id: 0 },
                dst_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
                trans: false,
            },
        };
        a.steps = usize::MAX;
        assert_eq!(
            advance(&k, &mut a, &mut shared, 0),
            Err(Stop::Budget {
                pc: 0,
                steps: usize::MAX
            })
        );
        a.steps = 7;
        assert_eq!(
            advance(&k, &mut a, &mut shared, 0),
            Err(Stop::Memory { pc: 0 })
        );
        a.pairs.pop();
        assert_eq!(
            advance(&k, &mut a, &mut shared, 0),
            Err(Stop::Control { pc: 0 })
        );
        assert_eq!((a.pc, a.steps), (0, 7));
    }
}
