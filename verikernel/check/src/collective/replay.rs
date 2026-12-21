//! Complete rank replay. In a two-shot program the home shard is reduced
//! exactly once before publication. All remaining stores follow the guard.
use super::address::*;
use super::aggregate::*;
use super::barrier::*;
use super::journal::*;
use super::layout::*;
use super::program::*;
use super::trace::*;
use verikernel_model::operational::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

spec fn shard(p: Plan, r: int, i: int) -> int {
    match p.family {
        Family::ReduceScatter => r,
        Family::TwoShotAllReduce => partner(r, i),
        _ => i,
    }
}

spec fn position(p: Plan, z: Prefix, i: int) -> bool {
    &&& z.st.pc == p.payload() + i * p.stride()
    &&& z.log.len() == p.tail() + i * p.output_events()
}

proof fn output(t: Thread, z: Prefix, i: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= i < t.a.plan.count(),
        position(t.a.plan, z, i),
    ensures
        out.ready(t),
        position(t.a.plan, out, i + 1),
        z.log.is_prefix_of(out.log),
        done(t.a.plan, t.rank, out.log, shard(t.a.plan, t.rank, i)),
{
    let p = t.a.plan;
    let r = t.rank;
    assert(p.output(t.ln, r, i));
    lemma_mul_is_distributive_add_other_way(p.stride(), i, 1);
    lemma_mul_is_distributive_add_other_way(p.output_events(), i, 1);
    match p.family {
        Family::AllReduce => reduce(t, z, i),
        Family::ReduceScatter => reduce(t, z, r),
        Family::AllGather => gather(t, z, i),
        Family::TwoShotAllReduce => {
            lemma_partner(p, r, i);
            gather(t, z, partner(r, i))
        },
    }
}

proof fn outputs(t: Thread, z: Prefix, count: nat) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        count <= t.a.plan.count(),
        position(t.a.plan, z, 0),
    ensures
        out.ready(t),
        position(t.a.plan, out, count as int),
        z.log.is_prefix_of(out.log),
        forall|i: int|
            0 <= i < count ==> done(
                t.a.plan,
                t.rank,
                out.log,
                #[trigger] shard(t.a.plan, t.rank, i),
            ),
    decreases count,
{
    if count == 0 {
        return z;
    }
    let p = t.a.plan;
    let r = t.rank;
    let u = outputs(t, z, (count - 1) as nat);
    let out = output(t, u, count - 1);
    chain(z.log, u.log, out.log);
    assert forall|i: int| 0 <= i < count implies done(p, r, out.log, #[trigger] shard(p, r, i)) by {
        let j = shard(p, r, i);
        if i < count - 1 {
            keep(u.log, out.log, p.write(r, j), Transfer::Store(j));
            if p.family is TwoShotAllReduce && j != r {
                keep(u.log, out.log, p.read_shard(r, j), Transfer::Gather(j));
            }
        }
    }
    out
}

proof fn scatter(t: Thread) -> (z: Prefix)
    requires
        t.valid(),
    ensures
        z.ready(t),
        z.st.pc == t.a.plan.releases(),
        z.log.len() == t.a.plan.outgoing(),
        t.a.plan.family is TwoShotAllReduce ==> recorded(
            z.log,
            t.a.plan.write(t.rank, t.rank),
            Transfer::Store(t.rank),
        ),
{
    let u = prologue(t);
    if t.a.plan.family is TwoShotAllReduce {
        reduce(t, u, t.rank)
    } else {
        u
    }
}

pub open spec fn returned(t: Thread, z: Prefix) -> bool {
    &&& z.valid(t) && complete(t.a.plan, t.rank, z.log)
    &&& z.st.pc + 1 == t.ln.len()
    &&& spec_is_terminated(t.ln, t.ctx(), z.st)
}

proof fn finish(t: Thread, w: Prefix) -> (out: Prefix)
    requires
        t.valid(),
        w.ready(t),
        position(t.a.plan, w, t.a.plan.count()),
        complete(t.a.plan, t.rank, w.log),
    ensures
        returned(t, out),
{
    let out = silent(t, w, w.st);
    assert(spec_is_terminated(t.ln, t.ctx(), out.st));
    out
}

pub proof fn execute(t: Thread) -> (z: Prefix)
    requires
        t.valid(),
    ensures
        returned(t, z),
{
    let p = t.a.plan;
    let r = t.rank;
    let u = scatter(t);
    let v = exchange(t, u);
    let w = outputs(t, v, p.count() as nat);
    chain(u.log, v.log, w.log);
    retain_sent(p, r, v.log, w.log);
    retain_probes(p, r, v.log, w.log);
    assert forall|j: int| p.produces(r, j) implies #[trigger] done(p, r, w.log, j) by {
        if p.family is TwoShotAllReduce && j == r {
            keep(u.log, w.log, p.write(r, r), Transfer::Store(r));
        } else {
            let i = match p.family {
                Family::ReduceScatter => 0int,
                Family::TwoShotAllReduce => ordinal(r, j),
                _ => j,
            };
            assert(0 <= i < p.count() && shard(p, r, i) == j);
            assert(done(p, r, w.log, shard(p, r, i)));
        }
    }
    assert(produced(p, r, w.log));
    assert(complete(p, r, w.log)) by {
        reveal(Prefix::faithful);
    }
    finish(t, w)
}

} // verus!
