//! Ordinary and butterfly rounds with shared-address and packed-word projections.
use super::*;
use crate::model_proofs::operational::core::*;
use crate::scalar::float::packed::*;
use crate::scalar::replay::fragments::{conversion, values};
use verikernel_model::fragments::*;
use verikernel_model::warp::rounds::words::{self, Packed};
use verimath_check::graph::formula::*;

verus! {

pub(in crate::scalar::replay) open spec fn addresses(
    k: &Prepared,
    p: Placement,
    contexts: Seq<ThreadContext>,
    a: Seq<State>,
    w: WarpState,
) -> bool {
    forall|i: int|
        0 <= i < 32 ==> address::placed(
            &k.contract,
            &k.launch,
            p,
            &(#[trigger] a[i]).addr,
            contexts[i],
            w.threads[i],
        )
}

pub(super) open spec fn lane_transfer(
    k: &Prepared,
    a: &State,
    b: &State,
    coords: ThreadCoords,
    inst: KernelInst,
    relative: bool,
) -> bool {
    ||| a.transfer(&k.contract, b, coords, inst)
    ||| relative && a.h_count == b.h_count && address::shared::transfer(
        &k.launch,
        &a.addr,
        &b.addr,
        inst,
    ) && a.bank@ == b.bank@ && a.writes@ == b.writes@ && a.values@ == b.values@
}

pub(super) fn advance_lane(
    k: &Prepared,
    a: &mut State,
    coords: ThreadCoords,
    inst: &KernelInst,
    pc: usize,
    relative: bool,
) -> (out: Result<(), Stop>)
    ensures
        out is Ok ==> lane_transfer(k, old(a), final(a), coords, *inst, relative),
{
    if relative && address::shared::step(&k.launch, &mut a.addr, inst) {
        Ok(())
    } else {
        a.advance(&k.contract, coords, inst, pc)
    }
}

pub(super) proof fn lemma_lane(
    k: &Prepared,
    placement: Option<Placement>,
    a: &State,
    b: &State,
    inst: KernelInst,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    lines: Seq<FlatPtxLine>,
    n: nat,
)
    requires
        static_vectors(&k.contract),
        cells::binding(&k.contract, inp, k.launch.params@, ctx, mem),
        a.represents(&k.contract, inp, ctx, pre, v, events),
        placement matches Some(p) ==> admissible(&k.launch, p) && address::placed(
            &k.contract,
            &k.launch,
            p,
            &a.addr,
            ctx,
            pre,
        ),
        lane_transfer(k, a, b, ctx.coords, inst, placement is Some),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
    ensures
        spec_step(lines, ctx, pre) is Next,
        ideal_step(lines, ctx, pre, v) is Some,
        ({
            let post = spec_step(lines, ctx, pre)->Next_0;
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            let trace = match spec_step_mem_event(lines, ctx, pre, n) {
                Some(e) => events.push(e),
                None => events,
            };
            &&& post.pc == pre.pc + 1
            &&& b.represents(&k.contract, inp, ctx, post, u, trace)
            &&& placement matches Some(p) ==> address::placed(
                &k.contract,
                &k.launch,
                p,
                &b.addr,
                ctx,
                post,
            )
        }),
{
    hide(cells::binding);
    hide(admissible);
    hide(State::transfer);
    hide(spec_exec_inst);
    hide(ideal_transfer);
    hide(image::represented);
    hide(coverage::tracking);
    let s = &k.contract;
    if a.transfer(s, b, ctx.coords, inst) {
        crate::scalar::replay::lemma_step(
            s,
            &k.launch,
            a,
            b,
            inst,
            inp,
            ctx,
            mem,
            pre,
            v,
            events,
            lines,
            n,
        );
    } else {
        let result = spec_exec_inst(inst, ctx, pre);
        let post = spec_step(lines, ctx, pre)->Next_0;
        assert(result is Ok);
        address::lemma_frame(s, &b.addr, ctx, result->Ok_0, post);
        registers::lemma_frame(a.bank@, old_at(&k.contract, inp), pre, v, post, v);
        image::lemma_frame(s, inp, ctx, pre, v, post, v, a.writes@, a.values@);
    }
}

// The destination is static even when the source depends on a predicate.
fn destination(line: &FlatPtxLine) -> (out: Option<Reg32>)
    ensures
        forall|id: u32, s: ThreadState|
            out != Some(Reg32 { id }) ==> #[trigger] words::origin(*line, s, id) == Some(id),
{
    let FlatPtxLine::Inst { inst } = line else { return None };
    match inst {
        KernelInst::MovU32 { dst_r, .. }
        | KernelInst::SelpU32 { dst_r, .. }
        | KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::MinU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. }
        | KernelInst::LdGlobalU32 { dst_r, .. }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, .. } => Some(*dst_r),
        _ => None,
    }
}

spec fn retained(
    line: FlatPtxLine,
    before: Seq<Option<[Float; 2]>>,
    after: Seq<Option<[Float; 2]>>,
) -> bool {
    &&& after.len() == before.len()
    &&& forall|id: u32|
        id < after.len() && (#[trigger] after[id as int]) is Some ==> {
            &&& after[id as int] == before[id as int]
            &&& forall|s: ThreadState| #[trigger] words::origin(line, s, id) == Some(id)
        }
}

fn clear(line: &FlatPtxLine, pairs: &mut Vec<Vec<Option<[Float; 2]>>>) -> (ok: bool)
    requires
        old(pairs)@.len() == 32,
    ensures
        ok ==> final(pairs)@.len() == 32 && forall|i: int|
            0 <= i < 32 ==> retained(*line, old(pairs)@[i]@, (#[trigger] final(pairs)@[i])@),
{
    let Some(d) = destination(line) else { return true };
    let mut i = 0usize;
    while i < 32
        invariant
            i <= 32,
            pairs@.len() == 32,
            old(pairs)@.len() == 32,
            forall|id: u32, s: ThreadState|
                d.id != id ==> #[trigger] words::origin(*line, s, id) == Some(id),
            forall|j: int| 0 <= j < i ==> retained(*line, old(pairs)@[j]@, (#[trigger] pairs@[j])@),
            forall|j: int| i <= j < 32 ==> #[trigger] pairs@[j] == old(pairs)@[j],
        decreases 32 - i,
    {
        if !conversion::clear_lane(&mut pairs[i], d) {
            return false;
        }
        assert(retained(*line, old(pairs)@[i as int]@, pairs@[i as int]@));
        i += 1;
    }
    true
}

pub(in crate::scalar::replay) closed spec fn transfer(
    k: &Prepared,
    g: int,
    a: Seq<State>,
    b: Seq<State>,
    before: Seq<Vec<Option<[Float; 2]>>>,
    after: Seq<Vec<Option<[Float; 2]>>>,
    pc: usize,
    dest: usize,
) -> bool {
    &&& super::transfer(k, g, a, b, pc, dest, true)
    &&& a.len() == 32 && b.len() == 32 && before.len() == 32 && after.len() == 32
    &&& forall|i: int|
        0 <= i < 32 ==> retained(k.module.lines@[pc as int], before[i]@, (#[trigger] after[i])@)
}

pub(in crate::scalar::replay) fn advance(
    guide: &mut Guide,
    k: &Prepared,
    lanes: &mut Vec<State>,
    pairs: &mut Vec<Vec<Option<[Float; 2]>>>,
    coords: &[ThreadCoords; 32],
    pc: usize,
    Ghost(g): Ghost<int>,
) -> (out: Result<usize, Stop>)
    requires
        old(guide).sound(&k.contract),
        old(lanes)@.len() == 32,
        old(pairs)@.len() == 32,
        k.jumps.bound(k.module.lines@),
        pc < k.module.lines@.len(),
        pc < usize::MAX,
        forall|i: int|
            0 <= i < 32 ==> #[trigger] coords@[i] == thread_coords(&k.launch, (g * 32 + i) as nat),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            &&& final(lanes)@.len() == 32 && final(pairs)@.len() == 32
            &&& transfer(
                k,
                g,
                old(lanes)@,
                final(lanes)@,
                old(pairs)@,
                final(pairs)@,
                pc,
                out->Ok_0,
            )
        },
{
    let dest = super::advance(guide, k, lanes, coords, pc, true, Ghost(g))?;
    if !clear(&k.module.lines[pc], pairs) {
        return Err(Stop::Address { pc });
    }
    Ok(dest)
}

proof fn lemma_retained(
    line: FlatPtxLine,
    s: ThreadState,
    t: ThreadState,
    v: Packed,
    id: u32,
    x: [Float; 2],
    at: spec_fn(Cell) -> real,
)
    requires
        values::pair(s, v, id, x, at),
        id < t.r.len(),
        t.r[id as int] == s.r[id as int],
        words::origin(line, s, id) == Some(id),
    ensures
        values::pair(t, words::transfer(line, s, v), id, x, at),
{
    hide(bf16_models);
    hide(words::transfer);
    hide(words::origin);
    let next = words::transfer(line, s, v);
    let n = t.r[id as int]->Some_0;
    assert forall|h: int| 0 <= h < 2 implies #[trigger] next.dom().contains((id, h)) by {
        assert(bf16_models(x[h], at, bf16_half(n as u32, h), v[(id, h)]));
        crate::model_proofs::warp_rounds::words::lemma_half(line, s, v, id, h);
    }
    assert forall|h: int| 0 <= h < 2 implies bf16_models(
        #[trigger] x[h],
        at,
        bf16_half(n as u32, h),
        next[(id, h)],
    ) by {
        crate::model_proofs::warp_rounds::words::lemma_half(line, s, v, id, h);
    }
}

proof fn lemma_row(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    v: Packed,
    at: spec_fn(Cell) -> real,
    before: Seq<Option<[Float; 2]>>,
    after: Seq<Option<[Float; 2]>>,
)
    requires
        s.pc < lines.len(),
        retained(lines[s.pc as int], before, after),
        spec_step(lines, ctx, s) == StepOutcome::Next(t) || t.r == s.r,
        s.r.len() == t.r.len(),
        before.len() == s.r.len(),
        forall|id: u32|
            id < before.len() && (#[trigger] before[id as int]) is Some ==> values::pair(
                s,
                v,
                id,
                before[id as int]->Some_0,
                at,
            ),
    ensures
        after.len() == t.r.len(),
        forall|id: u32|
            id < after.len() && (#[trigger] after[id as int]) is Some ==> values::pair(
                t,
                words::transfer(lines[s.pc as int], s, v),
                id,
                after[id as int]->Some_0,
                at,
            ),
{
    hide(spec_step);
    hide(words::transfer);
    hide(words::origin);
    let line = lines[s.pc as int];
    let next = words::transfer(line, s, v);
    assert forall|id: u32|
        id < after.len() && (#[trigger] after[id as int]) is Some implies values::pair(
        t,
        next,
        id,
        after[id as int]->Some_0,
        at,
    ) by {
        assert(words::origin(line, s, id) == Some(id));
        if t.r != s.r {
            crate::model_proofs::warp_rounds::words::lemma_word_source(lines, ctx, s, t, id, id);
        }
        assert(t.r[id as int] == s.r[id as int]);
        lemma_retained(line, s, t, v, id, after[id as int]->Some_0, at);
    }
}

pub(in crate::scalar::replay) proof fn lemma_step(
    k: &Prepared,
    g: int,
    a: Seq<State>,
    b: Seq<State>,
    before: &[Vec<Option<[Float; 2]>>],
    after: &[Vec<Option<[Float; 2]>>],
    pc: usize,
    dest: usize,
    n: nat,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    p: Placement,
    pre: WarpState,
    views: Seq<Packed>,
) -> (post: WarpState)
    requires
        pc < k.module.lines@.len(),
        static_vectors(&k.contract),
        admissible(&k.launch, p),
        transfer(k, g, a, b, before@, after@, pc, dest),
        rounds::participants(contexts),
        live(&k.contract, inp, contexts, a, pc, pre),
        addresses(k, p, contexts, a, pre),
        values::represents(before, pre, views, old_at(&k.contract, inp)),
        forall|i: int| 0 <= i < 32 ==> spec_state_well_formed(#[trigger] pre.threads[i]),
        forall|i: int|
            0 <= i < 32 ==> {
                let c = #[trigger] contexts[i];
                &&& c.coords == thread_coords(&k.launch, (g * 32 + i) as nat)
                &&& cells::binding(&k.contract, inp, k.launch.params@, c, mem)
            },
    ensures
        rounds::ordinary(k.module.lines@, contexts, n, pre, post) || rounds::collective(
            k.module.lines@,
            pre,
            post,
        ),
        rounds::full(post),
        b.len() == 32,
        after.len() == 32,
        forall|i: int| 0 <= i < 32 ==> spec_state_well_formed(#[trigger] post.threads[i]),
        live(&k.contract, inp, contexts, b, dest, post),
        addresses(k, p, contexts, b, post),
        values::represents(
            after,
            post,
            words::advance(k.module.lines@, pre, views),
            old_at(&k.contract, inp),
        ),
        k.module.lines@[pc as int] is Inst ==> dest == pc + 1,
{
    hide(State::represents);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(cells::binding);
    hide(words::transfer);
    hide(values::pair);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    let lines = k.module.lines@;
    let post = match lines[pc as int] {
        FlatPtxLine::Inst { inst } if inst is ShflSyncBflyF32 => lemma_collective(
            k,
            g,
            a,
            b,
            pc,
            dest,
            inst,
            inp,
            contexts,
            pre,
            true,
        ),
        _ => lemma_ordinary(k, g, a, b, pc, dest, n, inp, contexts, mem, pre, Some(p)),
    };
    let next = words::advance(lines, pre, views);
    assert forall|i: int| 0 <= i < 32 implies {
        let t = #[trigger] post.threads[i];
        let row = after[i]@;
        &&& spec_state_well_formed(t)
        &&& address::placed(&k.contract, &k.launch, p, &b[i].addr, contexts[i], t)
        &&& row.len() == t.r.len()
        &&& forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                t,
                next[i],
                id,
                row[id as int]->Some_0,
                old_at(&k.contract, inp),
            )
    } by {
        let s = pre.threads[i];
        let t = post.threads[i];
        match lines[pc as int] {
            FlatPtxLine::Inst { inst } if inst is ShflSyncBflyF32 => {
                lemma_shuffle_lane(lines, pre.threads, post.threads, i);
                address::lemma_frame(&k.contract, &a[i].addr, contexts[i], s, t);
            },
            _ => lemma_step_result_well_formed(lines, contexts[i], s),
        }
        lemma_row(
            lines,
            contexts[i],
            s,
            t,
            views[i],
            old_at(&k.contract, inp),
            before[i]@,
            after[i]@,
        );
    }
    post
}

} // verus!
