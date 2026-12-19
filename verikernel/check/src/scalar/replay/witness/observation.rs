//! Bind each selection to the old physical locals and the rows published at
//! the leader's old round. A common PC alone is not a participation proof.
use super::*;
use crate::model_proofs::satisfaction_realization::realization::*;
use fragments::shared::{addresses, Key};
use operand_rows::{projection, Rows};
use verikernel_model::satisfaction::grouped::{
    barrier::{self, warpgroup},
    publication::*,
    realization::{
        dispatch::{run, timeline},
        packet as physical,
    },
};
use verikernel_model::warp::{self, descriptor::issue as descriptors};

verus! {

pub(in crate::scalar::replay) proof fn lemma_window(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    z: Live,
    front: int,
    epoch: usize,
    end: Option<Option<nat>>,
    g: int,
    n: int,
    pc: usize,
)
    requires
        projected(k, c, x, ws, z),
        x.valid(k),
        epochs::frontier(x.block(k, c), z.xs, epoch as nat, front, end),
        n == 1 || n == 4,
        0 <= front <= g && g + n <= ws.len() == cta::warps(&k.launch),
        k.module.lines@ == kernel_lines(&k.program),
        forall|h: int| g <= h < g + n ==> (#[trigger] ws[h]).pc == pc,
        pc < k.module.lines@.len(),
    ensures
        forall|h: int|
            g <= h < g + n ==> {
                let a = #[trigger] z.xs[h];
                &&& timeline::stampable(x.block(k, c), h, a)
                &&& rounds::full(a.group.warp)
                &&& a.group.warp.threads[0].pc == pc
                &&& a.group.round == ws[h].steps
                &&& a.visits.len() == epoch
            },
{
    hide(Invocation::valid);
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    hide(barrier::eligible);
    hide(spec_state_well_formed);
    hide(address::placed);
    hide(State::represents);
    hide(fragments::values::represents);
    let b = x.block(k, c);
    assert forall|h: int| g <= h < g + n implies {
        let a = #[trigger] z.xs[h];
        &&& timeline::stampable(b, h, a)
        &&& rounds::full(a.group.warp)
        &&& a.group.warp.threads[0].pc == pc
        &&& a.group.round == ws[h].steps
        &&& a.visits.len() == epoch
    } by {
        epochs::lemma_peer(b, z.xs, epoch as nat, front, end, h);
        assert(ws[h].pc == pc);
        let w = z.xs[h].group.warp;
        assert(w.threads[0].pc == pc);
        assert(warp::warp_ready(b.lines, w.threads));
    }
}

pub(in crate::scalar::replay) open spec fn exact(
    l: &CoreLaunch,
    p: Placement,
    keys: Seq<Key>,
    e: Option<Access>,
) -> bool {
    &&& forall|i: int| 0 <= i < keys.len() ==> addresses::valid(l, p, #[trigger] keys[i])
    &&& forall|a: u32| #[trigger]
        row_starts(e).contains(a) <==> addresses::addrs(l, p, keys).to_set().contains(a as int)
    &&& forall|k: Key|
        addresses::valid(l, p, k) ==> (row_starts(e).contains(
            #[trigger] projection::physical(l, p, k),
        ) <==> keys.contains(k))
}

pub(in crate::scalar::replay) proof fn lemma_empty(l: &CoreLaunch, p: Placement)
    ensures
        exact(l, p, Seq::empty(), None),
{
    assert(addresses::addrs(l, p, Seq::empty()) =~= Seq::<int>::empty());
}

pub(in crate::scalar::replay) proof fn lemma_ordinary(
    k: &Prepared,
    c: int,
    done: Seq<int>,
    g: int,
    pc: usize,
    keys: Option<Vec<Key>>,
    x: Invocation,
    z: Live,
) -> (post: Live)
    requires
        issue::recorded(k, c, done, g, pc, keys, x),
        x.valid(k),
        execute(&k.launch, x.place, x.block(k, c), x.requests, done) == Some(z),
        service::fresh(z),
        0 <= g < z.xs.len(),
        pc < k.module.lines@.len(),
    ensures
        ({
            let l = &k.launch;
            let b = x.block(k, c);
            let p = x.place;
            let q = x.requests;
            let pre = trace(l, p, b, q, done);
            let rows = match keys {
                Some(v) => v@,
                None => Seq::empty(),
            };
            &&& pre is Some && pre->Some_0.live == z
            &&& dispatch::apply(l, p, b, q, z, g) == Some(post)
            &&& warpgroup::width(b, z.xs, g) == 1
            &&& execute(l, p, b, q, done.push(g)) == Some(post)
            &&& trace(l, p, b, q, done.push(g)) == Some(run::record(b, pre->Some_0, g, post))
            &&& exact(l, p, rows, post.seen.get((g, z.xs[g].group.round)))
        }),
{
    hide(Invocation::valid);
    hide(Invocation::block);
    hide(trace);
    hide(service);
    hide(dispatch::apply);
    hide(run::record);
    hide(warpgroup::together);
    hide(barrier::at_work);
    hide(row_starts);
    let l = &k.launch;
    let b = x.block(k, c);
    let p = x.place;
    let q = x.requests;
    let post = execute(l, p, b, q, done.push(g))->Some_0;
    crate::model_proofs::satisfaction_realization::dispatch::lemma_ordinary(l, p, b, q, z, g, post);
    lemma_select(l, p, b, q, done, g);
    let id = (g, z.xs[g].group.round);
    match keys {
        Some(v) => {
            let line = k.module.lines@[pc as int];
            let read = line matches FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { .. } };
            projection::lemma_matrix(l, p, v@, read, post.seen[id]);
        },
        None => {
            assert(!z.seen.dom().contains(id));
            lemma_empty(l, p);
        },
    }
    post
}

/// SS and RS use the pre-issue descriptor image, not the advanced banks.
pub(in crate::scalar::replay) proof fn lemma_packet(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    z: Live,
    g: int,
    r: &Rows,
    post: Live,
)
    requires
        0 <= g && g + 4 <= z.xs.len(),
        ({
            let op = physical::fetched(b, z.xs[g]);
            let id = (g, z.xs[g].group.round);
            &&& r.exact(l, p, descriptors::snapshot(physical::image(z, g)), op)
            &&& post.seen.get(id) == Some(physical::access(l, p, z, g, op))
        }),
    ensures
        exact(l, p, r.a@ + r.b@, post.seen.get((g, z.xs[g].group.round))),
{
    hide(Rows::exact);
    hide(physical::image);
    hide(descriptors::snapshot);
    hide(row_starts);
    let op = physical::fetched(b, z.xs[g]);
    let e = physical::access(l, p, z, g, op);
    projection::lemma_joint(l, p, descriptors::snapshot(physical::image(z, g)), op, r, e);
}

} // verus!
