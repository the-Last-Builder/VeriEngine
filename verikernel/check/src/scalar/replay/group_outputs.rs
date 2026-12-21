//! An installed tile must represent every reply allowed on the original
//! four warps. No lane may read a partially installed accumulator bank.
use super::banks::Warp;
use super::fragments::values;
use super::group_inputs::*;
use super::{group_dot, writeback, *};
use crate::scalar::float::*;
use crate::scalar::tensor::warpgroup::Fragments;
use verikernel_model::fragments::warpgroup as layout;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::launch::placement::Placement;
use verikernel_model::warp::descriptor::{issue as effect, issue::*, operands::*};
use verimath_check::graph::formula::*;

verus! {

proof fn lemma_output(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    old_warps: &[Warp],
    after: Seq<Warp>,
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    original: spec_fn(Cell) -> real,
    results: Seq<Float>,
    w: Request,
    t: int,
    i: int,
)
    requires
        group_dot::bound::inputs(l, p, x, op, old_warps, f, a, b, original),
        group_dot::staged(l.target_arch, f, old_warps, a, b, results),
        writeback::installed(old_warps@, after, f.destinations(), results),
        writes(l, p, snapshot(x), op, w),
        0 <= t < 128,
        0 <= i < f.destinations().len(),
    ensures
        ({
            let g = t / 32;
            let j = t % 32;
            let u = post(l, p, x, op, w).warps[g];
            let d = f.destinations()[i];
            let bank = after[g].lanes@[j].bank@;
            &&& d.id < bank.len() && bank[d.id as int] is Some
            &&& spec_current_f(u.threads[j], d) is Ok
            &&& models(
                bank[d.id as int]->Some_0,
                original,
                spec_current_f(u.threads[j], d)->Ok_0,
                ideal_reg(u.threads[j], u.ideals[j], d),
            )
        }),
{
    hide(effect::defined);
    hide(writes);
    hide(post);
    hide(group_dot::cell);
    hide(dot);
    hide(ideal);
    hide(Bf16Dot::permits);
    hide(ideal_reg);
    hide(models);
    group_dot::lemma_cell(l.target_arch, f, old_warps, a, b, results, t, i);
    group_dot::bound::lemma_cell(
        l,
        p,
        x,
        op,
        old_warps,
        f,
        a,
        b,
        original,
        t,
        i,
        results[t * (f.width() / 2) + i],
    );
    writeback::lemma_slot(old_warps@, after, f.destinations(), results, t, i);
    crate::model_proofs::fragments::warpgroup::lemma_d_coord(f.width(), t, i);
    let (row, col) = layout::d_coord(t, i);
    crate::model_proofs::warp_descriptor::issue::lemma_cell(l, p, x, op, w, row, col);
    assert(dot(l, p, snapshot(x), op, row, col).permits(l.target_arch, w[t][i].1));
}

proof fn lemma_lane(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    old_warps: &[Warp],
    after: Seq<Warp>,
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    inp: &InputState,
    results: Seq<Float>,
    w: Request,
    g: int,
    j: int,
    ctx: ThreadContext,
)
    requires
        group_dot::bound::inputs(l, p, x, op, old_warps, f, a, b, old_at(s, inp)),
        group_dot::staged(l.target_arch, f, old_warps, a, b, results),
        writeback::installed(old_warps@, after, f.destinations(), results),
        writes(l, p, snapshot(x), op, w),
        0 <= g < 4,
        0 <= j < 32,
        old_warps[g].lanes@[j].represents(
            s,
            inp,
            ctx,
            x.warps[g].threads[j],
            x.warps[g].ideals[j],
            x.warps[g].traces[j],
        ),
        address::placed(s, l, p, &old_warps[g].lanes@[j].addr, ctx, x.warps[g].threads[j]),
    ensures
        ({
            let u = post(l, p, x, op, w).warps[g];
            let h = after[g].lanes@[j];
            &&& spec_state_well_formed(u.threads[j])
            &&& u.threads[j].pc == x.warps[g].threads[j].pc + 1
            &&& u.threads[j].r == x.warps[g].threads[j].r
            &&& h.represents(s, inp, ctx, u.threads[j], u.ideals[j], u.traces[j])
            &&& address::placed(s, l, p, &h.addr, ctx, u.threads[j])
        }),
{
    hide(effect::defined);
    hide(writes);
    hide(post);
    hide(models);
    hide(image::represented);
    hide(coverage::tracking);
    hide(spec_state_well_formed);
    hide(group_dot::cell);
    let t = 32 * g + j;
    let y = post(l, p, x, op, w);
    crate::model_proofs::warp_descriptor::issue::lemma_frame(l, p, x, op, w, t);
    let pre = x.warps[g].threads[j];
    let next = y.warps[g].threads[j];
    let v = x.warps[g].ideals[j];
    let u = y.warps[g].ideals[j];
    let before = old_warps[g].lanes@[j];
    let h = after[g].lanes@[j];
    let d = f.destinations();
    assert(writeback::lane(&before, &h, d, results, t));
    address::lemma_frame(s, &before.addr, ctx, pre, next);
    image::lemma_frame(s, inp, ctx, pre, v, next, u, before.writes@, before.values@);
    assert forall|id: u32| id < h.bank@.len() implies match #[trigger] h.bank@[id as int] {
        None => next.f[id as int] == None,
        Some(value) => {
            let reg = RegF32 { id };
            &&& spec_current_f(next, reg) is Ok
            &&& models(
                value,
                old_at(s, inp),
                spec_current_f(next, reg)->Ok_0,
                ideal_reg(next, u, reg),
            )
        },
    } by {
        if ids(op).contains(id) {
            let i = slot(op, id);
            assert(d[i] == (RegF32 { id }));
            lemma_output(l, p, x, op, old_warps, after, f, a, b, old_at(s, inp), results, w, t, i);
        } else {
            assert forall|i: int| 0 <= i < d.len() implies id != (#[trigger] d[i]).id by {
                assert(ids(op)[i] == d[i].id);
            }
            assert(h.bank@[id as int] == before.bank@[id as int]);
            assert(next.f[id as int] == pre.f[id as int]);
            assert(u.regs.get(id) == v.regs.get(id));
        }
    }
}

/// Packed words are preserved by the physical response, not reconstructed
/// from an equality between rounded floating-point values.
proof fn lemma_packed(
    x: Image,
    y: Image,
    before: &Warp,
    after: &Warp,
    g: int,
    original: spec_fn(Cell) -> real,
)
    requires
        0 <= g < 4,
        effect::shape(x),
        effect::shape(y),
        x.packed == y.packed,
        after.pairs@ == before.pairs@,
        forall|j: int|
            0 <= j < 32 ==> (#[trigger] y.warps[g].threads[j]).r == x.warps[g].threads[j].r,
        forall|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
            bank@ == before.pairs@ ==> values::represents(bank, x.warps[g], x.packed[g], original),
    ensures
        forall|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
            bank@ == after.pairs@ ==> values::represents(bank, y.warps[g], y.packed[g], original),
{
    hide(values::pair);
    assert forall|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
        bank@ == after.pairs@ implies values::represents(
        bank,
        y.warps[g],
        y.packed[g],
        original,
    ) by {
        assert(values::represents(bank, x.warps[g], x.packed[g], original));
        assert forall|j: int| 0 <= j < 32 implies {
            let row = bank[j]@;
            &&& row.len() == (#[trigger] y.warps[g].threads[j]).r.len()
            &&& forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                    y.warps[g].threads[j],
                    y.packed[g][j],
                    id,
                    row[id as int]->Some_0,
                    original,
                )
        } by {
            let row = bank[j]@;
            let t = x.warps[g].threads[j];
            let u = y.warps[g].threads[j];
            assert(u.r == t.r);
            assert(row.len() == t.r.len());
            assert forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
                u,
                y.packed[g][j],
                id,
                row[id as int]->Some_0,
                original,
            ) by {
                super::fragments::accumulator::lemma_pair_frame(
                    t,
                    u,
                    x.packed[g][j],
                    id,
                    row[id as int]->Some_0,
                    original,
                );
            }
        }
    }
}

proof fn lemma_member(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    old_warps: &[Warp],
    after: Seq<Warp>,
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    inp: &InputState,
    results: Seq<Float>,
    contexts: Seq<ThreadContext>,
    request: Request,
    y: Image,
    g: int,
)
    requires
        banks_at(s, l, p, inp, contexts, old_warps@, x),
        group_dot::bound::inputs(l, p, x, op, old_warps, f, a, b, old_at(s, inp)),
        group_dot::staged(l.target_arch, f, old_warps, a, b, results),
        writeback::installed(old_warps@, after, f.destinations(), results),
        effect::response(l, p, x, op, request) == Some(y),
        0 <= g < 4,
    ensures
        after[g].ready(
            s,
            inp,
            l,
            p,
            contexts.subrange(32 * g, 32 * g + 32),
            y.warps[g],
            y.packed[g],
        ),
{
    hide(writes);
    hide(post);
    hide(effect::response);
    hide(group_dot::cell);
    hide(group_dot::bound::inputs);
    hide(spec_state_well_formed);
    hide(State::represents);
    hide(address::placed);
    hide(values::represents);
    let w = crate::model_proofs::warp_descriptor::issue::lemma_response(l, p, x, op, request, y);
    crate::model_proofs::warp_descriptor::issue::lemma_frame(l, p, x, op, w, 0);
    let c = contexts.subrange(32 * g, 32 * g + 32);
    assert(old_warps[g].ready(s, inp, l, p, c, x.warps[g], x.packed[g]));
    assert(writeback::warp(&old_warps[g], &after[g], f.destinations(), results, g));
    assert(verikernel_model::warp::rounds::full(y.warps[g]));
    assert(y.packed[g].len() == 32 && after[g].pairs@.len() == 32);
    assert forall|j: int| 0 <= j < 32 implies (#[trigger] y.warps[g].threads[j]).r
        == x.warps[g].threads[j].r by {
        crate::model_proofs::warp_descriptor::issue::lemma_frame(l, p, x, op, w, 32 * g + j);
    }
    assert forall|j: int|
        #![trigger after[g].lanes@[j]]
        #![trigger y.warps[g].threads[j]]
        #![trigger after[g].coords@[j]]
        #![trigger c[j]]
        0 <= j < 32 implies {
        let h = after[g].lanes@[j];
        let next = y.warps[g].threads[j];
        &&& after[g].coords@[j] == c[j].coords
        &&& after[g].pc == next.pc
        &&& spec_state_well_formed(next)
        &&& h.represents(s, inp, c[j], next, y.warps[g].ideals[j], y.warps[g].traces[j])
        &&& address::placed(s, l, p, &h.addr, c[j], next)
    } by {
        lemma_lane(s, l, p, x, op, old_warps, after, f, a, b, inp, results, w, g, j, c[j]);
    }
    lemma_packed(x, y, &old_warps[g], &after[g], g, old_at(s, inp));
    assert(c.len() == 32 && after[g].lanes@.len() == 32);
}

pub(super) proof fn lemma_installed(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    old_warps: &[Warp],
    after: Seq<Warp>,
    f: &Fragments,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    inp: &InputState,
    results: Seq<Float>,
    contexts: Seq<ThreadContext>,
    request: Request,
    y: Image,
)
    requires
        banks_at(s, l, p, inp, contexts, old_warps@, x),
        group_dot::bound::inputs(l, p, x, op, old_warps, f, a, b, old_at(s, inp)),
        group_dot::staged(l.target_arch, f, old_warps, a, b, results),
        writeback::installed(old_warps@, after, f.destinations(), results),
        effect::response(l, p, x, op, request) == Some(y),
    ensures
        banks_at(s, l, p, inp, contexts, after, y),
        y.packed == x.packed && y.shared == x.shared && y.values == x.values,
        forall|g: int|
            0 <= g < 4 ==> (#[trigger] after[g]).steps == old_warps[g].steps + 1 && after[g].pc
                == old_warps[g].pc + 1,
{
    hide(Warp::ready);
    hide(group_dot::bound::inputs);
    hide(effect::response);
    let w = crate::model_proofs::warp_descriptor::issue::lemma_response(l, p, x, op, request, y);
    crate::model_proofs::warp_descriptor::issue::lemma_frame(l, p, x, op, w, 0);
    assert forall|g: int| 0 <= g < 4 implies (#[trigger] after[g]).ready(
        s,
        inp,
        l,
        p,
        contexts.subrange(32 * g, 32 * g + 32),
        y.warps[g],
        y.packed[g],
    ) by {
        lemma_member(
            s,
            l,
            p,
            x,
            op,
            old_warps,
            after,
            f,
            a,
            b,
            inp,
            results,
            contexts,
            request,
            y,
            g,
        );
    }
}

} // verus!
