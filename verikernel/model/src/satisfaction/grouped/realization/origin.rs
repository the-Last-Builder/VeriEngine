//! From a service-time observation of one loaded half back to the reached
//! warp, register and half whose store published it. Equal bits, addresses
//! or program counters alone cannot identify a dynamic source.
use super::*;
use crate::fragments::*;
use crate::ir::*;
use crate::operational::*;
use crate::warp::matrix::{self, values::*};
use verimath_model::analysis::Cut;

verus! {

/// Use only the local machine state before this particular issue.
pub open spec fn values(z: Live, g: int) -> MatrixValues {
    MatrixValues { packed: z.views[g], shared: ideals(z.seen, z.xs[g].visits.len()) }
}

pub open spec fn instruction(b: Cta, x: Local) -> KernelInst {
    b.lines[x.group.warp.threads[0].pc as int]->Inst_inst
}

/// Reconstruct the whole placed transfer before selecting an operand.
proof fn lemma_transfer(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
) -> (result: (matrix::SharedRange, ValueTransfer))
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        eligible(f.cta, run(f.cta, s), g),
        at_work(f.cta, g, run(f.cta, s)[g]),
        placement::matrix::address(
            f.cta.lines[run(f.cta, s)[g].group.warp.threads[0].pc as int],
        ) is Some,
    ensures
        ({
            let b = f.cta;
            let z = image(f, s);
            let x = z.xs[g];
            let w = x.group.warp;
            let c = super::super::members(b.contexts, g);
            let k = x.visits.len();
            let shared = bits(z.seen, k);
            let v = values(z, g);
            let (r, t) = result;
            let i = (g, x.group.round);
            let next = image(f, s.push(g));
            &&& execute(l, p, b, q, s) == Some(z) && execute(l, p, b, q, s.push(g)) == Some(next)
            &&& separated(z.seen) && safe_issue(b, g, x, z.seen)
            &&& placement::matrix::step(l, p, b.lines, c, w, shared, v) == Some(t)
            &&& matrix_value_step(b.lines, c, r, w, shared, v) == Some(t)
            &&& matrix::matrix_step(b.lines, c, r, w, shared) == Some(t.physical)
            &&& matrix::valid_rows(
                r,
                w,
                placement::matrix::address(b.lines[w.threads[0].pc as int])->Some_0,
            )
            &&& next.xs[g].group.warp == t.physical.warp && next.views[g] == t.values.packed
            &&& f.events.get(i) == Some(record(k, t.physical, t.values.shared))
            &&& next.seen.get(i) == f.events.get(i)
            &&& (f.events[i].reads, f.events[i].writes.dom()) == footprint_at(instruction(b, x), w)
        }),
{
    hide(run);
    hide(execute);
    hide(checked);
    hide(step);
    hide(realized);
    hide(at_work);
    hide(placement::matrix::step);
    hide(matrix_value_step);
    hide(matrix::matrix_step);
    hide(work::evaluate);
    hide(words::advance);
    hide(footprint_at);
    hide(matrix::valid_rows);
    hide(safe_issue);
    hide(separated);
    hide(committed);
    hide(bits);
    hide(ideals);
    let b = f.cta;
    let z = image(f, s);
    let x = z.xs[g];
    let w = x.group.warp;
    let c = super::super::members(b.contexts, g);
    let k = x.visits.len();
    let shared = bits(z.seen, k);
    let v = values(z, g);
    let y = lemma_issue(l, p, f, q, s, g);
    work::lemma_effect(l, p, b, g, x, shared, v, q((g, x.group.round)), y);
    let t = placement::matrix::step(l, p, b.lines, c, w, shared, v)->Some_0;
    let (_, _, r) = placement::matrix::lemma_step(l, p, b.lines, c, w, shared, v, t);
    lemma_service(l, p, f, q, s, g);
    lemma_execution(l, p, f, q, s);
    lemma_execution(l, p, f, q, s.push(g));
    (r, t)
}

/// Exact position in a reached store's immutable source bank.
pub ghost struct Slot {
    pub lane: int,
    pub pos: int,
    pub half: int,
}

pub open spec fn valid(slot: Slot) -> bool {
    0 <= slot.lane < 32 && 0 <= slot.pos < 4 && 0 <= slot.half < 2
}

pub open spec fn reaches(z: Live, g: int, slot: Slot, r: Reg32, data: (u16, Cut)) -> bool {
    let s = z.xs[g].group.warp.threads[slot.lane];
    &&& valid(slot)
    &&& spec_current_r(s, r) matches Ok(n) && 0 <= n <= u32::MAX && bf16_half(n as u32, slot.half)
        == data.0
    &&& z.views[g][slot.lane].get((r.id, slot.half)) == Some(data.1)
}

pub open spec fn stored(b: Cta, z: Live, g: int, slot: Slot, a: int, data: (u16, Cut)) -> bool {
    let x = z.xs[g];
    let inst = instruction(b, x);
    &&& at_work(b, g, x) && inst is StMatrixX4B16
    &&& matrix::matrix_addr(
        matrix::rows(x.group.warp, inst->StMatrixX4B16_addr_r),
        inst->StMatrixX4B16_trans,
        slot.lane,
        slot.pos,
        slot.half,
    ) == a
    &&& reaches(z, g, slot, inst->StMatrixX4B16_vals_r4[slot.pos], data)
}

proof fn lemma_writer(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
    a: int,
) -> (slot: Slot)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        eligible(f.cta, run(f.cta, s), g),
        at_work(f.cta, g, run(f.cta, s)[g]),
        ({
            let i = (g, run(f.cta, s)[g].group.round);
            f.events.dom().contains(i) && f.events[i].writes.dom().contains(a)
        }),
    ensures
        ({
            let z = image(f, s);
            let i = (g, z.xs[g].group.round);
            &&& execute(l, p, f.cta, q, s) == Some(z)
            &&& stored(f.cta, z, g, slot, a, f.events[i].writes[a])
            &&& execute(l, p, f.cta, q, s.push(g)) matches Some(next) && next.seen.get(i) == Some(
                f.events[i],
            )
        }),
{
    hide(run);
    hide(step);
    hide(execute);
    hide(realized);
    hide(placement::matrix::step);
    hide(matrix_value_step);
    hide(matrix::matrix_step);
    hide(work::evaluate);
    hide(bits);
    hide(ideals);
    hide(matrix::footprint);
    hide(matrix::matrix_addr);
    let b = f.cta;
    let z = image(f, s);
    let x = z.xs[g];
    let w = x.group.warp;
    let k = x.visits.len();
    let shared = bits(z.seen, k);
    let v = values(z, g);
    let y = lemma_issue(l, p, f, q, s, g);
    work::lemma_effect(l, p, b, g, x, shared, v, q((g, x.group.round)), y);
    assert(instruction(b, x) is StMatrixX4B16);
    let inst = instruction(b, x);
    let addr = inst->StMatrixX4B16_addr_r;
    let trans = inst->StMatrixX4B16_trans;
    let src = inst->StMatrixX4B16_vals_r4;
    let (r, t) = lemma_transfer(l, p, f, q, s, g);
    matrix::lemma_footprint(r, w, addr, trans, a);
    let (lane, pos, half) = choose|ll: int, j: int, h: int|
        0 <= ll < 32 && 0 <= j < 4 && 0 <= h < 2 && #[trigger] matrix::matrix_addr(
            matrix::rows(w, addr),
            trans,
            ll,
            j,
            h,
        ) == a;
    lemma_store_values(
        b.lines,
        super::super::members(b.contexts, g),
        r,
        w,
        shared,
        v,
        t,
        addr,
        src,
        trans,
        lane,
        pos,
        half,
    );
    Slot { lane, pos, half }
}

pub open spec fn address(x: Local, addr: Reg32, trans: bool, slot: Slot) -> int {
    matrix::matrix_addr(matrix::rows(x.group.warp, addr), trans, slot.lane, slot.pos, slot.half)
}

/// A reached load observes both components of exactly one published pair.
proof fn lemma_receive(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
    slot: Slot,
) -> (i: Issue)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        eligible(f.cta, run(f.cta, s), g),
        at_work(f.cta, g, run(f.cta, s)[g]),
        valid(slot),
        instruction(f.cta, run(f.cta, s)[g]) == (KernelInst::LdMatrixX4B16 {
            addr_r: addr,
            dst_r4: d,
            trans,
        }),
    ensures
        ({
            let z = image(f, s);
            let x = z.xs[g];
            let a = address(x, addr, trans, slot);
            let next = image(f, s.push(g));
            let k = x.visits.len();
            &&& execute(l, p, f.cta, q, s) == Some(z) && execute(l, p, f.cta, q, s.push(g)) == Some(
                next,
            )
            &&& source(z.seen, k, a) == Some(i) && latest(z.seen, k, a, i)
            &&& z.seen.get(i) == Some(f.events[i])
            &&& reaches(next, g, slot, d[slot.pos], f.events[i].writes[a])
        }),
{
    hide(run);
    hide(step);
    hide(execute);
    hide(realized);
    hide(placement::matrix::step);
    hide(matrix::matrix_step);
    hide(matrix_value_step);
    hide(matrix::rows);
    hide(matrix::matrix_addr);
    hide(source);
    hide(bits);
    hide(ideals);
    let b = f.cta;
    let z = image(f, s);
    let x = z.xs[g];
    let c = super::super::members(b.contexts, g);
    let w = x.group.warp;
    let k = x.visits.len();
    let (r, t) = lemma_transfer(l, p, f, q, s, g);
    let i = lemma_read(
        b.lines,
        c,
        r,
        w,
        z.seen,
        k,
        t.physical,
        addr,
        d,
        trans,
        slot.lane,
        slot.pos,
        slot.half,
    );
    lemma_load_values(
        b.lines,
        c,
        r,
        w,
        bits(z.seen, k),
        values(z, g),
        t,
        addr,
        d,
        trans,
        slot.lane,
        slot.pos,
        slot.half,
    );
    i
}

/// Dynamic service indices are distinct from the issuer's local round and
/// from its barrier generation. The selected source may predate arbitrarily
/// many intervening generations that did not write the selected half.
pub ghost struct Origin {
    pub issue: Issue,
    pub writer: int,
    pub arrival: int,
    pub slot: Slot,
}

/// No successful read, producer, release, or previous image as a premise.
/// The response is for the actual next selection of an eligible warp.
pub proof fn lemma_origin(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
    slot: Slot,
) -> (o: Origin)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        eligible(f.cta, run(f.cta, s), g),
        at_work(f.cta, g, run(f.cta, s)[g]),
        valid(slot),
        instruction(f.cta, run(f.cta, s)[g]) == (KernelInst::LdMatrixX4B16 {
            addr_r: addr,
            dst_r4: d,
            trans,
        }),
    ensures
        ({
            let i = o.issue;
            let j = o.writer;
            let h = o.arrival;
            let b = f.cta;
            let z = image(f, s);
            let next = image(f, s.push(g));
            let x = z.xs[g];
            let k = x.visits.len();
            let a = address(x, addr, trans, slot);
            let write = image(f, s.take(j));
            let sync = image(f, s.take(h));
            let u = write.xs[i.0];
            let y = sync.xs[i.0];
            let generation = u.visits.len() as int;
            let data = f.events[i].writes[a];
            &&& 0 <= j < h < s.len() && s[j] == i.0 && s[h] == i.0
            &&& execute(l, p, b, q, s.take(j)) == Some(write) && u.group.round == i.1
            &&& stored(b, write, i.0, o.slot, a, data)
            &&& execute(l, p, b, q, s.take(j + 1)) matches Some(post) && post.seen.get(i) == Some(
                f.events[i],
            )
            &&& execute(l, p, b, q, s.take(h)) == Some(sync)
            &&& y.visits.len() == generation && at_barrier(
                b.lines,
                super::super::members(b.contexts, i.0),
                y.group.warp,
            )
            &&& released(b, z.xs, generation, x.visits[generation]) && y.group.warp.threads[0].pc
                == x.visits[generation]
            &&& execute(l, p, b, q, s) == Some(z) && generation < k
            &&& source(z.seen, k, a) == Some(i) && latest(z.seen, k, a, i) && latest(
                f.events,
                k,
                a,
                i,
            )
            &&& z.seen.get(i) == Some(f.events[i]) && f.events[i].generation == generation
            &&& execute(l, p, b, q, s.push(g)) == Some(next) && reaches(
                next,
                g,
                slot,
                d[slot.pos],
                data,
            )
        }),
{
    hide(run);
    hide(step);
    hide(execute);
    hide(at_work);
    hide(checked);
    hide(balanced);
    hide(separated);
    hide(committed);
    hide(eligible);
    hide(source);
    hide(stored);
    hide(reaches);
    hide(released);
    hide(at_barrier);
    let b = f.cta;
    let i = lemma_receive(l, p, f, q, s, g, addr, d, trans, slot);
    let a = address(run(b, s)[g], addr, trans, slot);
    lemma_indexed(l, p, f, q);
    let (j, h) = lemma_producer(b, f.paths, s, g, f.events, a, i);
    lemma_before(b, s, j);
    lemma_before(b, s, h);
    let src = lemma_writer(l, p, f, q, s.take(j), i.0, a);
    assert(s.take(j).push(i.0) =~= s.take(j + 1));
    lemma_execution(l, p, f, q, s.take(h));
    Origin { issue: i, writer: j, arrival: h, slot: src }
}

} // verus!
