//! One fetch stream for a full physical warp. Each round advances all lanes
//! from one reached snapshot or stops without claiming a joint execution.
use super::*;
use crate::model_proofs::warp::shuffle::*;
use verikernel_model::launch::placement::*;
use verikernel_model::satisfaction::grid::joint;
use verikernel_model::warp::{
    self,
    rounds::{self, WarpState},
    shuffle::*,
};

pub(super) mod placed;

verus! {

pub open spec fn represents(
    s: &OpSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    rows: Seq<Run>,
    end: WarpState,
) -> bool {
    forall|lane: int|
        0 <= lane < 32 ==> {
            let r = #[trigger] rows[lane];
            &&& coverage::tracking(s, inp, contexts[lane], end.traces[lane], r.writes@)
            &&& image::represented(
                s,
                inp,
                contexts[lane],
                end.threads[lane],
                end.ideals[lane],
                r.writes@,
                r.values@,
            )
        }
}

pub open spec fn returned_for(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    rows: Seq<Run>,
) -> bool {
    let init = spec_initial_state_for_program(p, mem);
    exists|end: WarpState| #[trigger]
        rounds::returned(kernel_lines(p), contexts, init, rows[0].steps as nat, end) && represents(
            s,
            inp,
            contexts,
            rows,
            end,
        )
}

pub open spec fn returned(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    g: int,
    rows: Seq<Run>,
) -> bool {
    &&& rows.len() == 32
    &&& forall|lane: int|
        0 <= lane < 32 ==> {
            let r = #[trigger] rows[lane];
            &&& r.steps == rows[0].steps
            &&& r.writes@.len() == r.values@.len()
        }
    &&& forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    |
        #![trigger cells::binding(s, &inp, l.params@, base, mem), grid_contexts(l, base, choices)]
        cells::binding(s, &inp, l.params@, base, mem) ==> returned_for(
            s,
            p,
            &inp,
            joint::members(grid_contexts(l, base, choices), g),
            mem,
            rows,
        )
}

pub(super) open spec fn live(
    s: &OpSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    lanes: Seq<State>,
    pc: usize,
    w: WarpState,
) -> bool {
    forall|i: int|
        #![trigger lanes[i]]
        #![trigger w.threads[i]]
        0 <= i < 32 ==> {
            &&& w.threads[i].pc == pc
            &&& lanes[i].represents(s, inp, contexts[i], w.threads[i], w.ideals[i], w.traces[i])
        }
}

spec fn reached(
    k: &Prepared,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    lanes: Seq<State>,
    pc: usize,
    n: nat,
) -> bool {
    let init = spec_initial_state_for_program(&k.program, mem);
    exists|w: WarpState| #[trigger]
        rounds::prefix(k.module.lines@, contexts, init, n, w) && live(
            &k.contract,
            inp,
            contexts,
            lanes,
            pc,
            w,
        )
}

// The existential is inside the binding but outside the lane quantifier:
// each input/choice family has one history, including all loop visits.
spec fn prefix(k: &Prepared, g: int, lanes: Seq<State>, pc: usize, n: nat) -> bool {
    let s = &k.contract;
    let l = &k.launch;
    forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    |
        #![trigger cells::binding(s, &inp, l.params@, base, mem), grid_contexts(l, base, choices)]
        cells::binding(s, &inp, l.params@, base, mem) ==> reached(
            k,
            &inp,
            joint::members(grid_contexts(l, base, choices), g),
            mem,
            lanes,
            pc,
            n,
        )
}

proof fn lemma_begin(k: &Prepared, g: int, lanes: Seq<State>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        0 <= g,
        g * 32 < grid_threads(&k.launch),
        lanes.len() == 32,
        forall|i: int|
            0 <= i < 32 ==> #[trigger] lanes[i].prefix(
                &k.contract,
                &k.program,
                &k.launch,
                thread_coords(&k.launch, (g * 32 + i) as nat),
                0,
                0,
            ),
    ensures
        prefix(k, g, lanes, 0, 0),
{
    hide(cells::binding);
    hide(State::represents);
    hide(rounds::prefix);
    let s = &k.contract;
    let l = &k.launch;
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    |
        #![trigger cells::binding(s, &inp, l.params@, base, mem), grid_contexts(l, base, choices)]
        cells::binding(s, &inp, l.params@, base, mem) implies reached(
        k,
        &inp,
        joint::members(grid_contexts(l, base, choices), g),
        mem,
        lanes,
        0,
        0,
    ) by {
        crate::model_proofs::satisfaction_grid::joint::lemma_members(l, base, choices, g);
        let contexts = joint::members(grid_contexts(l, base, choices), g);
        let init = spec_initial_state_for_program(&k.program, mem);
        let w = rounds::start(init);
        crate::model_proofs::warp_rounds::rounds::lemma_zero(k.module.lines@, contexts, init);
        assert forall|i: int| #![trigger lanes[i]] 0 <= i < 32 implies {
            &&& w.threads[i].pc == 0
            &&& lanes[i].represents(s, &inp, contexts[i], w.threads[i], w.ideals[i], w.traces[i])
        } by {
            let t = (g * 32 + i) as nat;
            assert(contexts[i] == grid_context(l, base, t, choices));
            lemma_grid_context_binding(s, l, &inp, base, mem, t, choices, base.scalar_choices);
            assert(cells::binding(s, &inp, l.params@, contexts[i], mem));
            assert(lanes[i].prefix(s, &k.program, l, thread_coords(l, t), 0, 0));
        }
        assert(live(s, &inp, contexts, lanes, 0, w));
    }
}

spec fn predicate(a: &State, line: FlatPtxLine) -> Option<bool> {
    match line {
        FlatPtxLine::BranchIf { pred, .. } => address::predicate_value(&a.addr, pred),
        _ => None,
    }
}

spec fn transfer(
    k: &Prepared,
    g: int,
    a: Seq<State>,
    b: Seq<State>,
    pc: usize,
    dest: usize,
    relative: bool,
) -> bool {
    let lines = k.module.lines@;
    match lines[pc as int] {
        FlatPtxLine::Inst { inst } => {
            &&& dest == pc + 1
            &&& if inst is ShflSyncBflyF32 {
                shuffle::transfer(a, b, inst)
            } else {
                forall|i: int|
                    #![trigger b[i]]
                    0 <= i < 32 ==> placed::lane_transfer(
                        k,
                        &a[i],
                        &b[i],
                        thread_coords(&k.launch, (g * 32 + i) as nat),
                        inst,
                        relative,
                    )
            }
        },
        line => {
            &&& a == b
            &&& forall|i: int|
                #![trigger a[i]]
                0 <= i < 32 ==> control::transfer(lines, pc, predicate(&a[i], line), dest)
        },
    }
}

proof fn lemma_ordinary(
    k: &Prepared,
    g: int,
    a: Seq<State>,
    b: Seq<State>,
    pc: usize,
    dest: usize,
    n: nat,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: WarpState,
    placement: Option<Placement>,
) -> (post: WarpState)
    requires
        a.len() == 32,
        b.len() == 32,
        pc < k.module.lines@.len(),
        static_vectors(&k.contract),
        transfer(k, g, a, b, pc, dest, placement is Some),
        placement matches Some(p) ==> admissible(&k.launch, p) && placed::addresses(
            k,
            p,
            contexts,
            a,
            pre,
        ),
        k.module.lines@[pc as int] matches FlatPtxLine::Inst { inst } ==> !(
        inst is ShflSyncBflyF32),
        rounds::participants(contexts),
        rounds::full(pre),
        live(&k.contract, inp, contexts, a, pc, pre),
        forall|i: int|
            0 <= i < 32 ==> {
                let c = #[trigger] contexts[i];
                &&& c.coords == thread_coords(&k.launch, (g * 32 + i) as nat)
                &&& cells::binding(&k.contract, inp, k.launch.params@, c, mem)
            },
    ensures
        rounds::ordinary(k.module.lines@, contexts, n, pre, post),
        placement matches Some(p) ==> placed::addresses(k, p, contexts, b, post),
        live(&k.contract, inp, contexts, b, dest, post),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(ideal_step);
    hide(State::represents);
    hide(placed::lane_transfer);
    hide(control::transfer);
    hide(cells::binding);
    let s = &k.contract;
    let lines = k.module.lines@;
    let post = WarpState {
        threads: Seq::new(32, |i: int| spec_step(lines, contexts[i], pre.threads[i])->Next_0),
        ideals: Seq::new(
            32,
            |i: int| ideal_step(lines, contexts[i], pre.threads[i], pre.ideals[i])->Some_0,
        ),
        traces: Seq::new(
            32,
            |i: int|
                match spec_step_mem_event(lines, contexts[i], pre.threads[i], n) {
                    Some(e) => pre.traces[i].push(e),
                    None => pre.traces[i],
                },
        ),
    };
    assert forall|i: int| #![trigger pre.threads[i]] #![trigger b[i]] 0 <= i < 32 implies {
        &&& spec_step(lines, contexts[i], pre.threads[i]) == StepOutcome::Next(post.threads[i])
        &&& ideal_step(lines, contexts[i], pre.threads[i], pre.ideals[i]) == Some(post.ideals[i])
        &&& post.threads[i].pc == dest
        &&& b[i].represents(s, inp, contexts[i], post.threads[i], post.ideals[i], post.traces[i])
        &&& placement matches Some(p) ==> address::placed(
            s,
            &k.launch,
            p,
            &b[i].addr,
            contexts[i],
            post.threads[i],
        )
    } by {
        match lines[pc as int] {
            FlatPtxLine::Inst { inst } => placed::lemma_lane(
                k,
                placement,
                &a[i],
                &b[i],
                inst,
                inp,
                contexts[i],
                mem,
                pre.threads[i],
                pre.ideals[i],
                pre.traces[i],
                lines,
                n,
            ),
            line => {
                reveal(State::represents);
                lemma_jump(
                    s,
                    &k.launch,
                    &a[i],
                    inp,
                    contexts[i],
                    pre.threads[i],
                    pre.ideals[i],
                    pre.traces[i],
                    lines,
                    n,
                    pc,
                    dest,
                    predicate(&a[i], line),
                );
            },
        }
    }
    post
}

proof fn lemma_collective(
    k: &Prepared,
    g: int,
    a: Seq<State>,
    b: Seq<State>,
    pc: usize,
    dest: usize,
    inst: KernelInst,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    relative: bool,
) -> (post: WarpState)
    requires
        a.len() == 32,
        b.len() == 32,
        pc < k.module.lines@.len(),
        transfer(k, g, a, b, pc, dest, relative),
        k.module.lines@[pc as int] == (FlatPtxLine::Inst { inst }),
        inst is ShflSyncBflyF32,
        contexts.len() == 32,
        rounds::full(pre),
        live(&k.contract, inp, contexts, a, pc, pre),
        forall|i: int| 0 <= i < 32 ==> spec_state_well_formed(#[trigger] pre.threads[i]),
    ensures
        rounds::collective(k.module.lines@, pre, post),
        forall|i: int| 0 <= i < 32 ==> (#[trigger] b[i]).addr == a[i].addr,
        live(&k.contract, inp, contexts, b, dest, post),
{
    hide(State::represents);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    hide(shuffle_ready);
    let lines = k.module.lines@;
    assert(warp::warp_ready(lines, pre.threads));
    shuffle::lemma_exchange(
        &k.contract,
        inp,
        a,
        b,
        inst,
        lines,
        contexts,
        pre.threads,
        pre.ideals,
        pre.traces,
    );
    let post = WarpState {
        threads: shuffle_step(lines, pre.threads)->Some_0,
        ideals: ideal_shuffle_step(lines, pre.threads, pre.ideals)->Some_0,
        traces: pre.traces,
    };
    assert forall|i: int| 0 <= i < 32 implies #[trigger] post.threads[i].pc == dest by {
        lemma_shuffle_lane(lines, pre.threads, post.threads, i);
    }
    post
}

proof fn lemma_advance_group(
    k: &Prepared,
    g: int,
    a: Seq<State>,
    b: Seq<State>,
    pc: usize,
    dest: usize,
    n: nat,
)
    requires
        static_vectors(&k.contract),
        0 <= g,
        g * 32 + 32 <= grid_threads(&k.launch),
        a.len() == 32,
        b.len() == 32,
        pc < k.module.lines@.len(),
        prefix(k, g, a, pc, n),
        transfer(k, g, a, b, pc, dest, false),
    ensures
        prefix(k, g, b, dest, n + 1),
{
    hide(cells::binding);
    hide(live);
    hide(transfer);
    hide(rounds::ordinary);
    hide(rounds::collective);
    let s = &k.contract;
    let l = &k.launch;
    let lines = k.module.lines@;
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    |
        #![trigger cells::binding(s, &inp, l.params@, base, mem), grid_contexts(l, base, choices)]
        cells::binding(s, &inp, l.params@, base, mem) implies reached(
        k,
        &inp,
        joint::members(grid_contexts(l, base, choices), g),
        mem,
        b,
        dest,
        n + 1,
    ) by {
        let contexts = joint::members(grid_contexts(l, base, choices), g);
        let init = spec_initial_state_for_program(&k.program, mem);
        assert(reached(k, &inp, contexts, mem, a, pc, n));
        let pre = choose|w: WarpState| #[trigger]
            rounds::prefix(lines, contexts, init, n, w) && live(s, &inp, contexts, a, pc, w);
        let post = match lines[pc as int] {
            FlatPtxLine::Inst { inst } if inst is ShflSyncBflyF32 => {
                lemma_grid_initial_state(s, &k.program, l, &inp, base, mem);
                crate::model_proofs::warp_rounds::memory::lemma_prefix_memory(
                    lines,
                    contexts,
                    init,
                    n,
                    pre,
                );
                lemma_collective(k, g, a, b, pc, dest, inst, &inp, contexts, pre, false)
            },
            _ => {
                assert forall|i: int| 0 <= i < 32 implies {
                    let c = #[trigger] contexts[i];
                    &&& c.coords == thread_coords(l, (g * 32 + i) as nat)
                    &&& cells::binding(s, &inp, l.params@, c, mem)
                } by {
                    let t = (g * 32 + i) as nat;
                    assert(contexts[i] == grid_context(l, base, t, choices));
                    lemma_grid_context_binding(
                        s,
                        l,
                        &inp,
                        base,
                        mem,
                        t,
                        choices,
                        base.scalar_choices,
                    );
                }
                lemma_ordinary(k, g, a, b, pc, dest, n, &inp, contexts, mem, pre, None)
            },
        };
        crate::model_proofs::warp_rounds::rounds::lemma_next(lines, contexts, init, n, pre, post);
    }
}

pub(super) open spec fn extracted(a: &State, r: &Run, n: usize) -> bool {
    &&& r.steps == n
    &&& r.writes@ == a.writes@
    &&& r.values@ == a.values@
    &&& r.writes@.len() == r.values@.len()
}

proof fn lemma_finish(k: &Prepared, g: int, a: Seq<State>, pc: usize, n: usize, rows: Seq<Run>)
    requires
        a.len() == 32,
        rows.len() == 32,
        pc < k.module.lines@.len(),
        k.module.lines@ == kernel_lines(&k.program),
        k.module.lines@[pc as int] is Ret,
        prefix(k, g, a, pc, n as nat),
        0 <= g,
        g * 32 + 32 <= grid_threads(&k.launch),
        forall|i: int| #![trigger rows[i]] 0 <= i < 32 ==> extracted(&a[i], &rows[i], n),
    ensures
        returned(&k.contract, &k.program, &k.launch, g, rows),
{
    hide(cells::binding);
    hide(rounds::prefix);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    assert(rows[0].steps == n);
    let s = &k.contract;
    let l = &k.launch;
    let lines = k.module.lines@;
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    |
        #![trigger cells::binding(s, &inp, l.params@, base, mem), grid_contexts(l, base, choices)]
        cells::binding(s, &inp, l.params@, base, mem) implies returned_for(
        s,
        &k.program,
        &inp,
        joint::members(grid_contexts(l, base, choices), g),
        mem,
        rows,
    ) by {
        let contexts = joint::members(grid_contexts(l, base, choices), g);
        let init = spec_initial_state_for_program(&k.program, mem);
        assert(reached(k, &inp, contexts, mem, a, pc, n as nat));
        let end = choose|w: WarpState| #[trigger]
            rounds::prefix(lines, contexts, init, n as nat, w) && live(s, &inp, contexts, a, pc, w);
        assert forall|i: int| 0 <= i < 32 implies spec_step(
            lines,
            contexts[i],
            #[trigger] end.threads[i],
        ) == StepOutcome::Terminated(end.threads[i]) by {
            assert(end.threads[i].pc == pc);
        }
        assert(rounds::returned(lines, contexts, init, n as nat, end));
        assert(represents(s, &inp, contexts, rows, end));
    }
}

fn advance(
    guide: &mut Guide,
    k: &Prepared,
    lanes: &mut Vec<State>,
    coords: &[ThreadCoords; 32],
    pc: usize,
    relative: bool,
    Ghost(g): Ghost<int>,
) -> (out: Result<usize, Stop>)
    requires
        old(guide).sound(&k.contract),
        old(lanes)@.len() == 32,
        k.jumps.bound(k.module.lines@),
        pc < k.module.lines@.len(),
        pc < usize::MAX,
        forall|i: int|
            0 <= i < 32 ==> #[trigger] coords@[i] == thread_coords(&k.launch, (g * 32 + i) as nat),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> final(lanes)@.len() == 32 && transfer(
            k,
            g,
            old(lanes)@,
            final(lanes)@,
            pc,
            out->Ok_0,
            relative,
        ),
{
    let lines = &k.module.lines;
    let s = &k.contract;
    let ghost before = lanes@;
    match &lines[pc] {
        FlatPtxLine::Inst { inst } => {
            let collective = matches!(inst, KernelInst::ShflSyncBflyF32 { .. });
            if collective && !shuffle::exchange(lanes, inst) {
                return Err(Stop::Float { pc });
            }
            let mut i = 0usize;
            while i < 32
                invariant
                    i <= 32,
                    lanes@.len() == 32,
                    before.len() == 32,
                    guide.sound(s),
                    s == &k.contract,
                    before == old(lanes)@,
                    pc < k.module.lines@.len(),
                    pc < usize::MAX,
                    k.module.lines@[pc as int] == (FlatPtxLine::Inst { inst: *inst }),
                    collective <==> *inst is ShflSyncBflyF32,
                    forall|j: int|
                        0 <= j < 32 ==> #[trigger] coords@[j] == thread_coords(
                            &k.launch,
                            (g * 32 + j) as nat,
                        ),
                    collective ==> shuffle::transfer(before, lanes@, *inst),
                    !collective ==> forall|j: int|
                        i <= j < 32 ==> #[trigger] lanes@[j] == before[j],
                    !collective ==> forall|j: int|
                        #![trigger lanes@[j]]
                        0 <= j < i ==> placed::lane_transfer(
                            k,
                            &before[j],
                            &lanes@[j],
                            coords@[j],
                            *inst,
                            relative,
                        ),
                decreases 32 - i,
            {
                if !collective {
                    if let Err(stop) = placed::advance_lane(
                        k,
                        &mut lanes[i],
                        coords[i],
                        inst,
                        pc,
                        relative,
                    ) {
                        return Err(stop);
                    }
                }
                guide.observe(s, pc, &k.shifts, &lanes[i].bank);
                i += 1;
            }
            Ok(pc + 1)
        },
        line => {
            let bit = match line {
                FlatPtxLine::BranchIf { pred, .. } => address::predicate(&lanes[0].addr, *pred),
                _ => None,
            };
            let Some(dest) = control::next(&k.jumps, lines, pc, bit) else {
                return Err(Stop::Control { pc });
            };
            if let FlatPtxLine::BranchIf { pred, .. } = line {
                let mut i = 1usize;
                while i < 32
                    invariant
                        1 <= i <= 32,
                        lanes@ == before,
                        before.len() == 32,
                        k.jumps.bound(lines@),
                        guide.sound(&k.contract),
                        lines == &k.module.lines,
                        before == old(lanes)@,
                        pc < lines@.len(),
                        lines@[pc as int] matches FlatPtxLine::BranchIf { pred: p, .. } && p
                            == *pred,
                        forall|j: int|
                            #![trigger before[j]]
                            0 <= j < i ==> control::transfer(
                                lines@,
                                pc,
                                address::predicate_value(&before[j].addr, *pred),
                                dest,
                            ),
                    decreases 32 - i,
                {
                    let bit = address::predicate(&lanes[i].addr, *pred);
                    let Some(next) = control::next(&k.jumps, lines, pc, bit) else {
                        return Err(Stop::Control { pc });
                    };
                    if dest != next {
                        return Err(Stop::Control { pc });
                    }
                    i += 1;
                }
            } else if let FlatPtxLine::Label { .. } = line {
                guide.observe(s, pc, &k.shifts, &lanes[0].bank);
            }
            Ok(dest)
        },
    }
}

pub(super) fn finish(mut lanes: Vec<State>, steps: usize, pc: usize, rows: &mut Vec<Run>) -> (out:
    Result<(), Stop>)
    requires
        lanes@.len() == 32,
    ensures
        out is Ok ==> {
            let n = old(rows)@.len() as int;
            &&& final(rows)@.len() == n + 32
            &&& final(rows)@.take(n) == old(rows)@
            &&& forall|i: int|
                #![trigger final(rows)@[i]]
                n <= i < n + 32 ==> extracted(&lanes@[i - n], &final(rows)@[i], steps)
        },
{
    let ghost before = lanes@;
    let ghost prefix = rows@;
    let ghost n = prefix.len() as int;
    let mut i = 0usize;
    while i < 32
        invariant
            i <= 32,
            rows@.len() == n + i,
            n == prefix.len(),
            forall|j: int| 0 <= j < n ==> #[trigger] rows@[j] == prefix[j],
            lanes@.len() == 32,
            before.len() == 32,
            forall|j: int| i <= j < 32 ==> #[trigger] lanes@[j] == before[j],
            forall|j: int|
                #![trigger rows@[j]]
                n <= j < n + i ==> extracted(&before[j - n], &rows@[j], steps),
        decreases 32 - i,
    {
        let a = &mut lanes[i];
        if a.writes.len() != a.values.len() {
            return Err(Stop::Memory { pc });
        }
        let mut writes = Vec::new();
        let mut values = Vec::new();
        core::mem::swap(&mut a.writes, &mut writes);
        core::mem::swap(&mut a.values, &mut values);
        rows.push(Run { steps, writes, values });
        i += 1;
    }
    assert(rows@.take(n) =~= prefix);
    Ok(())
}

pub(super) fn initialize(k: &Prepared, g: u64) -> (out: Result<
    (Vec<State>, [ThreadCoords; 32]),
    Stop,
>)
    ensures
        out is Ok ==> {
            let (lanes, coords) = out->Ok_0;
            let l = &k.launch;
            let p = &k.program;
            &&& grid_geometry(l)
            &&& l.block[0] % 32 == 0
            &&& g * 32 + 32 <= grid_threads(l)
            &&& lanes@.len() == 32
            &&& forall|i: int|
                0 <= i < 32 ==> #[trigger] coords@[i] == thread_coords(l, (g * 32 + i) as nat)
            &&& forall|i: int|
                0 <= i < 32 ==> {
                    let a = #[trigger] lanes@[i];
                    &&& address::blank(&a.addr, p.reg_r_count, p.reg_rd_count, p.reg_p_count)
                    &&& static_vectors(&k.contract) ==> a.prefix(
                        &k.contract,
                        p,
                        l,
                        coords@[i],
                        0,
                        0,
                    )
                }
        },
{
    let l = &k.launch;
    let Ok(count) = crate::scalar::threads(l) else {
        return Err(Stop::Control { pc: 0 });
    };
    if l.block[0] % 32 != 0 || g > u64::MAX / 32 || g * 32 >= count {
        return Err(Stop::Control { pc: 0 });
    }
    proof {
        crate::model_proofs::satisfaction_grid::joint::lemma_members(
            l,
            arbitrary(),
            |_: nat, _: nat| 0int,
            g as int,
        );
    }
    let mut coords = [unit_coords();32];
    let mut lanes = Vec::<State>::with_capacity(32);
    let p = &k.program;
    while lanes.len() < 32
        invariant
            lanes@.len() <= 32,
            l == &k.launch,
            p == &k.program,
            grid_geometry(l),
            l.block[0] % 32 == 0,
            g * 32 + 32 <= grid_threads(l) <= u64::MAX,
            forall|j: int|
                0 <= j < lanes@.len() ==> #[trigger] coords@[j] == thread_coords(
                    l,
                    (g * 32 + j) as nat,
                ),
            forall|j: int|
                0 <= j < lanes@.len() ==> {
                    let a = #[trigger] lanes@[j];
                    &&& address::blank(&a.addr, p.reg_r_count, p.reg_rd_count, p.reg_p_count)
                    &&& static_vectors(&k.contract) ==> a.prefix(
                        &k.contract,
                        p,
                        l,
                        coords@[j],
                        0,
                        0,
                    )
                },
        decreases 32 - lanes.len(),
    {
        let i = lanes.len();
        let Some(c) = coordinates(l, g * 32 + i as u64) else {
            return Err(Stop::Control { pc: 0 });
        };
        let Some(a) = State::new(&k.contract, p, l, c) else {
            return Err(Stop::RegisterLimit);
        };
        coords[i] = c;
        lanes.push(a);
    }
    Ok((lanes, coords))
}

/// `g` is the global warp number. Fuel is the common per-lane fetch limit,
/// so no product of the fetched count and the width is needed here.
pub(in crate::scalar) fn replay(guide: &mut Guide, k: &Prepared, g: u64, limit: usize) -> (out:
    Result<Vec<Run>, Stop>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        g * 32 < grid_threads(&k.launch),
        static_vectors(&k.contract),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            let rows = out->Ok_0@;
            &&& rows.len() == 32 && rows[0].steps < limit
            &&& forall|i: int|
                0 <= i < 32 ==> {
                    let r = #[trigger] rows[i];
                    &&& r.steps == rows[0].steps
                    &&& r.writes@.len() == r.values@.len()
                }
            &&& returned(&k.contract, &k.program, &k.launch, g as int, rows)
        },
{
    let lines = &k.module.lines;
    let (mut lanes, coords) = initialize(k, g)?;
    proof {
        lemma_begin(k, g as int, lanes@);
    }
    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < lines.len()
        invariant
            lines == &k.module.lines,
            lines@ == kernel_lines(&k.program),
            k.jumps.bound(lines@),
            g * 32 + 32 <= grid_threads(&k.launch),
            static_vectors(&k.contract),
            forall|j: int|
                0 <= j < 32 ==> #[trigger] coords@[j] == thread_coords(
                    &k.launch,
                    (g * 32 + j) as nat,
                ),
            steps <= limit,
            guide.sound(&k.contract),
            lanes@.len() == 32,
            prefix(k, g as int, lanes@, pc, steps as nat),
        decreases limit - steps,
    {
        if steps == limit {
            return Err(Stop::Budget { pc, steps });
        }
        let ghost before = lanes@;
        if matches!(&lines[pc], FlatPtxLine::Ret) {
            let mut rows = Vec::with_capacity(32);
            finish(lanes, steps, pc, &mut rows)?;
            proof {
                lemma_finish(k, g as int, before, pc, steps, rows@);
            }
            return Ok(rows);
        }
        let dest = advance(guide, k, &mut lanes, &coords, pc, false, Ghost(g as int))?;
        proof {
            lemma_advance_group(k, g as int, before, lanes@, pc, dest, steps as nat);
        }
        pc = dest;
        steps += 1;
    }
    Err(Stop::MissingReturn)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        float,
        tests::{inputs, program},
    };
    use verikernel_format::emit::lower_and_encode_ptx;
    use verikernel_model::ir::KernelInst::*;
    use verikernel_model::launch::{CmpOp, TargetArch};
    use verimath_check::numerics::affine;
    use verimath_model::opspec::Extent;

    const R: Reg32 = Reg32 { id: 0 };
    const LIMIT: Reg32 = Reg32 { id: 1 };
    const P: Pred = Pred { id: 0 };
    const PTR: Reg64 = Reg64 { id: 0 };
    const OFFSET: Reg64 = Reg64 { id: 1 };
    const F: RegF32 = RegF32 { id: 0 };

    // Exercise replay independently of admission, using the emitter's physical
    // program and the jump table built from exactly those lines.
    fn lowered(program: KernelProgram) -> Prepared {
        let (mut contract, mut launch) = inputs(TargetArch::Sm90a);
        launch.block[0] = 64;
        for b in &mut contract.domain.buffers {
            b.shape[0] = Extent::Const { val: 64 };
        }
        let (module, ptx) = lower_and_encode_ptx(&launch, &program).unwrap();
        let jumps = control::build(&module.lines).unwrap();
        Prepared {
            replay: crate::scalar::ReplayPlan::Enumerate,
            threads: 64,
            fetch_limit: 64 * 64,
            max_cells: 64,
            jumps,
            shifts: Vec::new(),
            contract,
            program,
            launch,
            outputs: vec![None, Some(0)],
            module,
            ptx,
        }
    }

    #[test]
    fn placed_aliases_clear_only_redefined_pairs() {
        use address::shared::{install_base, install_packed, relative};
        use verikernel_model::launch::{CoreSharedDecl, SharedElemKind};

        let copy = Reg32 { id: 2 };
        let untouched = Reg32 { id: 3 };
        let mut p = program(vec![
            ReadSpecial {
                dst_r: LIMIT,
                reg: SpecialReg::LaneId,
            },
            AddU32 {
                dst_r: R,
                lhs_r: LIMIT,
                rhs_u32: U32Operand::Reg { reg: R },
            },
            MovU32 {
                dst_r: copy,
                src_u32: U32Operand::Reg { reg: R },
            },
            MadLoU32 {
                dst_r: copy,
                a_r: LIMIT,
                b_u32: U32Operand::Imm { val: 2 },
                c_r: copy,
            },
            AddU32 {
                dst_r: LIMIT,
                lhs_r: LIMIT,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            AddU32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: U32Operand::Reg { reg: LIMIT },
            },
            MovU32 {
                dst_r: R,
                src_u32: U32Operand::Reg { reg: untouched },
            },
        ]);
        p.reg_r_count = 4;
        let mut k = lowered(p);
        k.launch.static_smem_bytes = 128;
        k.launch.shared_regions.push(CoreSharedDecl {
            region_id: 7,
            name: b"tile".to_vec(),
            align_bytes: 16,
            elem_bytes: 1,
            count: 128,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        });
        let coords = std::array::from_fn(|i| coordinates(&k.launch, 32 + i as u64).unwrap());
        let mut lanes: Vec<_> = coords
            .iter()
            .map(|c| {
                let mut a = State::new(&k.contract, &k.program, &k.launch, *c).unwrap();
                assert!(install_base(&k.launch, &mut a.addr, R, 7));
                for dst in [LIMIT, copy, untouched] {
                    assert!(install_packed(&mut a.addr, dst));
                }
                a
            })
            .collect();
        let x = float::immediate(1f32.to_bits()).unwrap();
        let mut pairs = vec![vec![None, Some([x; 2]), Some([x; 2]), Some([x; 2])]; 32];
        let mut guide = Guide::empty();
        for pc in 0..6 {
            assert_eq!(
                placed::advance(
                    &mut guide,
                    &k,
                    &mut lanes,
                    &mut pairs,
                    &coords,
                    pc,
                    Ghost::assume_new()
                ),
                Ok(pc + 1)
            );
            for pair in &pairs {
                assert!(pair[1].is_none());
                assert_eq!(pair[2].is_some(), pc < 2);
                assert!(pair[3].is_some());
            }
        }
        for (i, a) in lanes.iter().enumerate() {
            assert_eq!(
                relative(&k.launch, &a.addr, R, 1),
                Some((7, 2 * i as u32 + 4))
            );
            assert_eq!(
                relative(&k.launch, &a.addr, copy, 1),
                Some((7, 3 * i as u32))
            );
        }
        assert_eq!(
            placed::advance(
                &mut guide,
                &k,
                &mut lanes,
                &mut pairs,
                &coords,
                6,
                Ghost::assume_new()
            ),
            Err(Stop::Address { pc: 6 })
        );
    }

    fn butterfly(offset: u32, trips: u32) -> KernelProgram {
        let mut p = program(vec![
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::TidX,
            },
            MulWideU32 {
                dst_rd: OFFSET,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            LoadParamU64 {
                dst_rd: PTR,
                param_id: 0,
            },
            AddU64 {
                dst_rd: PTR,
                lhs_rd: PTR,
                rhs_rd: OFFSET,
            },
            LdGlobalF32 {
                dst_f: F,
                addr_rd: PTR,
            },
            MovU32 {
                dst_r: R,
                src_u32: U32Operand::Imm { val: 0 },
            },
            MovU32 {
                dst_r: LIMIT,
                src_u32: U32Operand::Imm { val: trips },
            },
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::LaneId,
            },
            MulWideU32 {
                dst_rd: OFFSET,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            LoadParamU64 {
                dst_rd: PTR,
                param_id: 1,
            },
            AddU64 {
                dst_rd: PTR,
                lhs_rd: PTR,
                rhs_rd: OFFSET,
            },
            StGlobalF32 {
                addr_rd: PTR,
                val_f: F,
            },
        ]);
        p.reg_r_count = 2;
        p.reg_p_count = 1;
        p.body.insert(
            7,
            KernelStmt::WhileLtU32 {
                site_id: 80,
                iv: R,
                limit: LIMIT,
                step: 1,
                cond_pred: P,
                loop_state_u32: vec![],
                loop_state_f32: vec![],
                body: vec![KernelStmt::Inst {
                    site_id: 81,
                    inst: ShflSyncBflyF32 {
                        dst_f: F,
                        src_f: F,
                        offset,
                        clamp: 31,
                        membermask: u32::MAX,
                    },
                }],
            },
        );
        p
    }

    #[test]
    fn in_place_exchanges_use_current_peers_and_global_warp_coordinates() {
        for (offset, trips) in [(0, 1), (1, 1), (31, 2), (31, 3)] {
            let k = lowered(butterfly(offset, trips));
            let steps = 16 + 6 * trips as usize;
            for g in [0, 1] {
                let rows = replay(&mut Guide::empty(), &k, g, steps + 1).unwrap();
                assert_eq!(rows.len(), 32);
                for (i, r) in rows.iter().enumerate() {
                    let lane = i as u32;
                    let peer = if trips % 2 == 0 { lane } else { lane ^ offset };
                    let source = Cell {
                        buffer: 0,
                        index: g as u32 * 32 + peer,
                    };
                    assert_eq!(r.steps, steps);
                    assert_eq!(
                        r.writes,
                        [Cell {
                            buffer: 1,
                            index: lane
                        }]
                    );
                    assert_eq!(r.values.len(), 1);
                    assert!(affine::equivalent(
                        r.values[0].ideal,
                        float::input(source, None).ideal
                    ));
                }
            }
            assert_eq!(
                replay(&mut Guide::empty(), &k, 1, steps).err(),
                Some(Stop::Budget {
                    pc: k.module.lines.len() - 1,
                    steps
                })
            );
            assert_eq!(
                super::super::replay(
                    &mut Guide::empty(),
                    &k,
                    coordinates(&k.launch, 32).unwrap(),
                    steps + 1
                )
                .err(),
                Some(Stop::Unsupported { pc: 10 })
            );
        }
    }

    #[test]
    fn last_lane_taking_another_edge_stops_the_entire_warp() {
        let mut p = program(vec![
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::LaneId,
            },
            SetpU32 {
                dst_p: P,
                op: CmpOp::Lt,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 31 },
            },
        ]);
        p.reg_p_count = 1;
        p.body.push(KernelStmt::If {
            site_id: 70,
            cond: P,
            then_body: vec![KernelStmt::Inst {
                site_id: 71,
                inst: MovU32 {
                    dst_r: R,
                    src_u32: U32Operand::Imm { val: 0 },
                },
            }],
            else_body: vec![],
        });
        let k = lowered(p);
        assert_eq!(
            replay(&mut Guide::empty(), &k, 1, 32).err(),
            Some(Stop::Control { pc: 2 })
        );
    }

    #[test]
    fn grouped_dispatch_preserves_ownership_and_charges_both_returns() {
        use crate::scalar::{
            compare::Mismatch, ledger, outputs::Issue, prepare, LowerError, PrepareError,
        };
        use crate::{verify, Pending, Verdict};
        use verikernel_format::{
            launch::freeze_launch, operator::freeze_spec, program::freeze_program,
        };
        use verimath_model::{
            opspec::{Mode, TolerancePolicy, ToleranceScale},
            CoreDy,
        };
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        for b in &mut s.domain.buffers {
            b.shape[0] = Extent::Const { val: 64 };
        }
        let sb = freeze_spec(&s).unwrap();
        l.block[0] = 64;
        let lb = freeze_launch(&l).unwrap();
        let mut p = butterfly(31, 2);
        let collides = freeze_program(&p).unwrap();
        assert!(matches!(
            verify(&sb, &collides, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Collision {
                thread: 32,
                cell: Cell {
                    buffer: 1,
                    index: 0
                }
            })
        ));
        let KernelStmt::Inst {
            inst: ReadSpecial { reg, .. },
            ..
        } = &mut p.body[8]
        else {
            panic!("expected the output index")
        };
        *reg = SpecialReg::TidX;
        let pb = freeze_program(&p).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Output(Issue::Mismatch {
                mismatch: Mismatch::ExactBitsUnsupported,
                ..
            }))
        ));
        s.numerics.mode = Mode::ExactAlgebraic;
        s.numerics.default_tolerance = Some(TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 0, e: 0 },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        });
        let sb = freeze_spec(&s).unwrap();
        let Verdict::Pass(good) = verify(&sb, &pb, &lb, None).verdict else {
            panic!("two swaps must restore each warp")
        };
        let mut k = prepare(&sb, &pb, &lb).unwrap();
        assert_eq!(good.emit(), k.ptx);
        k.fetch_limit = 64 * (16 + 2 * 6 + 1);
        assert_eq!(
            ledger::group::collect(&mut Guide::empty(), &k)
                .unwrap()
                .writes
                .len(),
            64
        );
        k.fetch_limit -= 1;
        assert_eq!(
            ledger::group::collect(&mut Guide::empty(), &k).err(),
            Some(ledger::Error::Replay {
                thread: 32,
                stop: Stop::Budget {
                    pc: k.module.lines.len() - 1,
                    steps: 28
                }
            })
        );
        for width in [1, 16, 33] {
            l.block[0] = width;
            let partial = freeze_launch(&l).unwrap();
            assert!(
                matches!(verify(&sb,&pb,&partial,None).verdict,Verdict::Inconclusive(Pending::PartialWarp{width:n}) if n==width)
            );
        }
        for (offset, clamp, membermask) in [
            (32, 31, u32::MAX),
            (31, 15, u32::MAX),
            (31, 31, 0x7fff_ffff),
        ] {
            let KernelStmt::WhileLtU32 { body, .. } = &mut p.body[7] else {
                panic!("expected the exchange loop")
            };
            body[0] = KernelStmt::Inst {
                site_id: 81,
                inst: ShflSyncBflyF32 {
                    dst_f: F,
                    src_f: F,
                    offset,
                    clamp,
                    membermask,
                },
            };
            let bad = freeze_program(&p).unwrap();
            assert!(matches!(
                verify(&sb, &bad, &lb, None).verdict,
                Verdict::Inconclusive(Pending::Preparation(PrepareError::Lower(
                    LowerError::UnsupportedOpcode { site_id: 81 }
                )))
            ));
        }
    }

    #[test]
    fn a_divergent_branch_cannot_issue_a_subset_as_a_warp() {
        use crate::{verify, Pending, Verdict};
        use verikernel_format::{
            launch::freeze_launch, operator::freeze_spec, program::freeze_program,
        };
        let (s, mut l) = inputs(TargetArch::Sm120);
        l.block[0] = 32;
        let mut p = program(vec![
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::LaneId,
            },
            SetpU32 {
                dst_p: P,
                op: CmpOp::Lt,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 31 },
            },
        ]);
        p.reg_p_count = 1;
        p.body.push(KernelStmt::If {
            site_id: 70,
            cond: P,
            then_body: vec![KernelStmt::Inst {
                site_id: 71,
                inst: ShflSyncBflyF32 {
                    dst_f: F,
                    src_f: F,
                    offset: 1,
                    clamp: 31,
                    membermask: u32::MAX,
                },
            }],
            else_body: vec![],
        });
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&p).unwrap();
        let lb = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Warp {
                first_thread: 0,
                stop: Stop::Control { pc: 2 }
            })
        ));
    }
}
