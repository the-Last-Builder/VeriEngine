//! Consume each returned group in lane order, preserving the exact slice
//! on which replay established the joint endpoint. No per-lane reruns.
use super::replay::group;
use super::*;
use verikernel_model::satisfaction::grid::joint;

verus! {

pub open spec fn rows(runs: Seq<Run>, g: int) -> Seq<Run>
    recommends
        0 <= g && 32 * g + 32 <= runs.len(),
{
    runs.subrange(32 * g, 32 * g + 32)
}

pub open spec fn groups(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, runs: Seq<Run>) -> bool {
    &&& runs.len() % 32 == 0
    &&& forall|g: int|
        0 <= g && 32 * g < runs.len() ==> group::returned(s, p, l, g, #[trigger] rows(runs, g))
}

pub open spec fn assembled(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
) -> bool {
    &&& runs.len() == grid_threads(l)
    &&& groups(s, p, l, runs)
    &&& paired(runs, w, f)
}

proof fn lemma_extend_groups(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    added: Seq<Run>,
    g: int,
)
    requires
        groups(s, p, l, runs),
        g * 32 == runs.len(),
        group::returned(s, p, l, g, added),
    ensures
        groups(s, p, l, runs + added),
{
    let next = runs + added;
    assert forall|j: int| 0 <= j && 32 * j < next.len() implies group::returned(
        s,
        p,
        l,
        j,
        #[trigger] rows(next, j),
    ) by {
        if j < g {
            assert(rows(next, j) =~= rows(runs, j));
        } else {
            assert(j == g);
            assert(rows(next, j) =~= added);
        }
    }
}

fn record(
    ledger: &mut Ledger,
    mut batch: Vec<Run>,
    start: u64,
    Ghost(runs): Ghost<Seq<Run>>,
) -> (out: Result<(), Error>)
    requires
        paired(runs, old(ledger).writes@, old(ledger).values@),
        batch@.len() == 32,
        start + 32 <= u64::MAX,
        forall|i: int|
            0 <= i < 32 ==> (#[trigger] batch@[i]).writes@.len() == batch@[i].values@.len(),
    ensures
        out is Ok ==> paired(runs + batch@, final(ledger).writes@, final(ledger).values@),
{
    let ghost original = batch@;
    let mut i = 0usize;
    while i < 32
        invariant
            i <= 32,
            start + 32 <= u64::MAX,
            batch@.len() == original.len() == 32,
            forall|j: int| i <= j < 32 ==> #[trigger] batch@[j] == original[j],
            forall|j: int|
                0 <= j < 32 ==> (#[trigger] original[j]).writes@.len() == original[j].values@.len(),
            paired(runs + original.take(i as int), ledger.writes@, ledger.values@),
        decreases 32 - i,
    {
        let mut row = Run { steps: 0, writes: Vec::new(), values: Vec::new() };
        core::mem::swap(&mut row, &mut batch[i]);
        let ghost prev = (ledger.writes@, ledger.values@);
        if let Some(cell) = ledger.append(row) {
            return Err(Error::Collision { thread: start + i as u64, cell });
        }
        proof {
            let prefix = runs + original.take(i as int);
            lemma_extend(prefix, prev.0, prev.1, original[i as int]);
            assert(prefix.push(original[i as int]) =~= runs + original.take(i + 1));
        }
        i += 1;
    }
    assert(original.take(32) =~= original);
    Ok(())
}

pub(in crate::scalar) fn collect(guide: &mut Guide, k: &Prepared) -> (out: Result<Ledger, Error>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        k.threads == grid_threads(&k.launch),
        static_f32(&k.contract),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> exists|runs: Seq<Run>| #[trigger]
            assembled(
                &k.contract,
                &k.program,
                &k.launch,
                runs,
                out->Ok_0.writes@,
                out->Ok_0.values@,
            ),
{
    let mut ledger = Ledger { writes: Vec::new(), values: Vec::new() };
    let ghost mut runs = Seq::<Run>::empty();
    let mut remaining = k.fetch_limit;
    let mut g = 0u64;
    while g * 32 < k.threads
        invariant
            grid_geometry(&k.launch),
            k.launch.block[0] % 32 == 0,
            g * 32 == runs.len() <= k.threads == grid_threads(&k.launch),
            static_f32(&k.contract),
            k.module.lines@ == kernel_lines(&k.program),
            k.jumps.bound(k.module.lines@),
            guide.sound(&k.contract),
            paired(runs, ledger.writes@, ledger.values@),
            groups(&k.contract, &k.program, &k.launch, runs),
        decreases k.threads - 32 * g,
    {
        proof {
            joint::lemma_members(&k.launch, arbitrary(), |_: nat, _: nat| 0int, g as int);
        }
        let batch = match group::replay(guide, k, g, remaining / 32) {
            Ok(r) => r,
            Err(stop) => return Err(Error::Replay { thread: g * 32, stop }),
        };
        remaining -= (batch[0].steps + 1) * 32;
        let ghost part = batch@;
        record(&mut ledger, batch, g * 32, Ghost(runs))?;
        proof {
            lemma_extend_groups(&k.contract, &k.program, &k.launch, runs, part, g as int);
            runs = runs + part;
        }
        g += 1;
    }
    let result: Result<Ledger, Error> = Ok(ledger);
    assert(assembled(
        &k.contract,
        &k.program,
        &k.launch,
        runs,
        result->Ok_0.writes@,
        result->Ok_0.values@,
    ));
    result
}

} // verus!
