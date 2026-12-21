//! Value transfer for one reached four-warp instruction. Keep the attempted
//! rows for proxy ordering; success alone does not release a result. A failed
//! transfer may have marked reads or installed a prefix: discard the CTA.
use super::banks::Warp;
use super::fragments::shared::{addresses::*, events, gather, Key, Line, Shared};
use super::group_inputs::*;
use super::operand_rows::{self, Rows};
use super::*;
use crate::scalar::tensor::warpgroup::{decode, Fragments};
use verikernel_model::launch::placement::*;
use verikernel_model::satisfaction::grouped::publication::*;
use verikernel_model::warp::descriptor::{issue as effect, issue::*, operands::*};
use verimath_check::graph::formula::*;

verus! {

spec fn prepared(
    l: &CoreLaunch,
    op: KernelInst,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    k: usize,
    r: &Rows,
    f: &Fragments,
    mid: Map<Key, Line>,
    a: &[[Float; 8]],
    b: &[[Float; 8]],
    d: Seq<Float>,
) -> bool {
    &&& decoded(f, op)
    &&& forall|s: &OpSpec, p: Placement, c: Seq<ThreadContext>, z: Snapshot| #[trigger]
        operand_rows::placed(s, l, p, src@, c, z) && admissible(l, p) ==> r.exact(l, p, z, op)
    &&& gather::sampled(before, mid, r.a@, a@, k)
    &&& gather::sampled(mid, after, r.b@, b@, k)
    &&& group_dot::staged(l.target_arch, f, src, a, b, d)
    &&& writeback::installed(src@, dst, f.destinations(), d)
}

pub(super) closed spec fn transfer(
    l: &CoreLaunch,
    op: KernelInst,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    k: usize,
    r: &Rows,
) -> bool {
    exists|f: &Fragments, mid: Map<Key, Line>, a: &[[Float; 8]], b: &[[Float; 8]], d: Seq<Float>|
     #[trigger]
        prepared(l, op, src, dst, before, after, k, r, f, mid, a, b, d)
}

/// `group` is the physical warpgroup ordinal in the CTA. The issuing
/// scheduler must also prove all four participants reached this instruction.
pub(super) fn advance(
    p: &KernelProgram,
    l: &CoreLaunch,
    group: u32,
    op: &KernelInst,
    warps: &mut [Warp],
    shared: &mut Shared,
    k: usize,
) -> (out: Result<Rows, Stop>)
    requires
        old(warps).len() == 4,
        old(shared).valid(),
    ensures
        final(shared).valid(),
        out is Ok ==> {
            &&& crate::scalar::tensor::warpgroup::valid(p, l, group, op)
            &&& transfer(
                l,
                *op,
                old(warps),
                final(warps)@,
                old(shared).view(),
                final(shared).view(),
                k,
                &out->Ok_0,
            )
            &&& old(warps).len() == 4 && final(warps).len() == 4
            &&& forall|g: int|
                0 <= g < 4 ==> {
                    let x = old(warps)[g];
                    let y = #[trigger] final(warps)[g];
                    &&& x.coords == y.coords && y.lanes@.len() == 32 && y.pairs@.len() == 32
                    &&& y.pc == x.pc + 1 && y.steps == x.steps + 1
                }
        },
{
    let pc = warps[0].pc;
    let Some(f) = decode(p, l, group, op) else {
        return Err(Stop::Unsupported { pc });
    };
    assert(decoded(&f, *op));
    let Some(rows) = operand_rows::plan(l, warps, op) else {
        return Err(Stop::Memory { pc });
    };
    let Some(a) = shared.gather(rows.a.as_slice(), k) else {
        return Err(Stop::Memory { pc });
    };
    let ghost mid = shared.view();
    let Some(b) = shared.gather(rows.b.as_slice(), k) else {
        return Err(Stop::Memory { pc });
    };
    let a = a.as_slice();
    let b = b.as_slice();
    let Some(results) = group_dot::stage(l.target_arch, &f, warps, a, b) else {
        return Err(Stop::Float { pc });
    };
    if !writeback::install(warps, &f, results.as_slice()) {
        return Err(Stop::Control { pc });
    }
    assert(prepared(
        l,
        *op,
        old(warps),
        warps@,
        old(shared).view(),
        shared.view(),
        k,
        &rows,
        &f,
        mid,
        a,
        b,
        results@,
    ));
    Ok(rows)
}

/// The issuer binds the snapshot and leader to a reached, ordered CTA
/// prefix. The single published read covers both operands, including aliases.
pub(super) proof fn lemma_transfer(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    c: Seq<ThreadContext>,
    x: Image,
    op: KernelInst,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    k: usize,
    r: &Rows,
    ev: Map<Issue, Access>,
    i: Issue,
    request: Request,
) -> (y: Image)
    requires
        transfer(l, op, src, dst, before, after, k, r),
        admissible(l, p),
        banks_at(s, l, p, inp, c, src@, x),
        events::represents(l, p, before, ev, k, old_at(s, inp)),
        x.shared == bits(ev, k as nat) && x.values == ideals(ev, k as nat),
        !ev.dom().contains(i),
    ensures
        ({
            let e = Access {
                generation: k as nat,
                reads: footprint(l, p, snapshot(x), op),
                writes: Map::empty(),
            };
            &&& r.exact(l, p, snapshot(x), op)
            &&& clear(ev, k as nat, e.reads, Set::empty())
            &&& events::represents(l, p, after, ev.insert(i, e), k, old_at(s, inp))
            &&& effect::response(l, p, x, op, request) == Some(y)
            &&& banks_at(s, l, p, inp, c, dst, y)
            &&& y.packed == x.packed && y.shared == x.shared && y.values == x.values
        }),
{
    hide(footprint);
    hide(banks_at);
    hide(events::represents);
    hide(group_dot::staged);
    hide(group_dot::bound::inputs);
    hide(effect::response);
    hide(writeback::installed);
    hide(operand_rows::placed);
    hide(clear);
    hide(admissible);
    let (f, mid, a, b, d) = choose|
        f: &Fragments,
        mid: Map<Key, Line>,
        a: &[[Float; 8]],
        b: &[[Float; 8]],
        d: Seq<Float>,
    | #[trigger]
        prepared(l, op, src, dst, before, after, k, r, f, mid, a, b, d);
    lemma_placed(s, l, p, inp, c, src@, x);
    let z = snapshot(x);
    assert(r.exact(l, p, z, op));
    let e = operand_rows::record::lemma_record(
        l,
        p,
        z,
        op,
        r,
        before,
        mid,
        after,
        ev,
        k,
        old_at(s, inp),
        a@,
        b@,
        i,
    );
    assert(e.writes.dom() =~= Set::<int>::empty());
    events::lemma_valid(l, p, before, ev, k, old_at(s, inp));
    assert(sampled(l, p, x, op, a, b, old_at(s, inp)));
    assert forall|g: int| #![trigger src[g]] 0 <= g < 4 implies exists|
        bank: &[Vec<Option<[Float; 2]>>],
    | #[trigger]
        bank@ == src[g].pairs@ && fragments::values::represents(
            bank,
            x.warps[g],
            x.packed[g],
            old_at(s, inp),
        ) by {
        reveal(banks_at);
        reveal(group_dot::staged);
        assert(src[g].pairs@.len() == 32);
        let bank = choose|bank: &[Vec<Option<[Float; 2]>>]| #[trigger] bank@ == src[g].pairs@;
        assert(src[g].ready(
            s,
            inp,
            l,
            p,
            c.subrange(32 * g, 32 * g + 32),
            x.warps[g],
            x.packed[g],
        ));
        assert(fragments::values::represents(bank, x.warps[g], x.packed[g], old_at(s, inp)));
    }
    lemma_defined(s, l, p, inp, c, x, op, src, f, a, b, d);
    super::group_inputs::lemma_progress(l, p, x, op, src, f, a, b, old_at(s, inp), d, request);
    let y = effect::response(l, p, x, op, request)->Some_0;
    group_outputs::lemma_installed(s, l, p, x, op, src, dst, f, a, b, inp, d, c, request, y);
    y
}

} // verus!
