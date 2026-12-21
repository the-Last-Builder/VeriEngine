//! Link every subtree to the registers consumed by the next add. A right
//! subtree preserves the left result, including across intervening loads.
use super::image::*;
use super::journal::*;
use super::numeric::*;
use super::program::*;
use super::trace::*;
use super::transfer::*;
use crate::model_proofs::hardware::scalar::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub proof fn chain(a: Log, b: Log, c: Log)
    requires
        a.is_prefix_of(b),
        b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert(a =~= c.take(a.len() as int));
}

pub proof fn keep(a: Log, b: Log, i: int, op: Transfer)
    requires
        a.is_prefix_of(b),
        recorded(a, i, op),
    ensures
        recorded(b, i, op),
{
    assert(a[i] == b[i]);
}

proof fn combine(t: Thread, z: Prefix, i: int, j: int, x: int, y: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= i < j < t.a.n(),
        addition(t.ln, z.st.pc as int, i, j),
        z.st.f[i] == Some(x),
        z.st.f[j] == Some(y),
        Storage::F32.finite(x),
        Storage::F32.finite(y),
        abs(Storage::F32.decode(x) + Storage::F32.decode(y)) <= 9real,
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 1,
        out.log == z.log,
        out.st.f == z.st.f.update(i, Some(sum_word(t.a.layout.target, x, y))),
{
    reveal(scalar::spec_scalar_result);
    let st = z.st;
    let arch = t.a.layout.target;
    let line = t.ln[st.pc as int];
    let op = line->Inst_inst;
    lemma_add(arch, x, y);
    let word = sum_word(arch, x, y);
    assert(scalar::spec_scalar_result(op, arch, st) == Ok(add_rn_f32(arch, x, y)));
    assert(scalar::spec_scalar_word(op, t.ctx(), st) == Ok(word));
    let u = ThreadState { scalar_ordinal: st.scalar_ordinal + 1, ..spec_set_f(st, i as u32, word) };
    silent(t, z, u)
}

proof fn subtree(t: Thread, z: Prefix, j: int, i: int, n: nat) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= j < t.a.n(),
        0 <= i,
        !(t.a.plan.family is AllGather),
        1 <= n,
        i + n <= t.a.n(),
        reduction(t.ln, z.st.pc as int, j, i, n),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 5 * n - 1,
        out.log.len() == z.log.len() + 2 * n,
        z.log.is_prefix_of(out.log),
        out.st.f[i] == Some(tree(t.a.layout.target, t.a.column(j), i, n)),
        forall|k: int| 0 <= k < i ==> #[trigger] out.st.f[k] == z.st.f[k],
    decreases n,
{
    reveal(reduction);
    if n == 1 {
        let op = Transfer::Input(i, j);
        fetch(t, z, op, i)
    } else {
        let m = n / 2;
        let k = (n - m) as nat;
        let arch = t.a.layout.target;
        let xs = t.a.column(j);
        let u = subtree(t, z, j, i, m);
        let v = subtree(t, u, j, i + m, k);
        assert(v.st.f[i] == u.st.f[i]);
        assert(bounded(xs, i, m) && bounded(xs, i + m, k));
        lemma_tree(arch, xs, i, m);
        lemma_tree(arch, xs, i + m, k);
        let out = combine(t, v, i, i + m, tree(arch, xs, i, m), tree(arch, xs, i + m, k));
        chain(z.log, u.log, v.log);
        assert forall|b: int| 0 <= b < i implies #[trigger] out.st.f[b] == z.st.f[b] by {
            assert(v.st.f[b] == u.st.f[b]);
        }
        out
    }
}

pub proof fn reduce(t: Thread, z: Prefix, j: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= j < t.a.n(),
        !(t.a.plan.family is AllGather),
        reduce_store(t.ln, z.st.pc as int, t.rank, j, t.a.n() as nat),
        t.a.plan.produces(t.rank, j),
        z.log.len() + 2 * t.a.n() + 1 == t.a.plan.write(t.rank, j),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 5 * t.a.n() + 3,
        out.log.len() == z.log.len() + 2 * t.a.n() + 2,
        z.log.is_prefix_of(out.log),
        recorded(out.log, t.a.plan.write(t.rank, j), Transfer::Store(j)),
{
    reveal(Scene::result);
    let n = t.a.n() as nat;
    let xs = t.a.column(j);
    let arch = t.a.layout.target;
    let u = subtree(t, z, j, 0, n);
    assert(bounded(xs, 0, n));
    lemma_tree(arch, xs, 0, n);
    lemma_sum_range(tree(arch, xs, 0, n));
    let out = write(t, u, j, tree(arch, xs, 0, n));
    chain(z.log, u.log, out.log);
    out
}

pub proof fn gather(t: Thread, z: Prefix, j: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= j < t.a.n(),
        t.a.plan.family is AllGather || (t.a.plan.family is TwoShotAllReduce && j != t.rank
            && z.log.len() + 1 == t.a.plan.read_shard(t.rank, j)),
        load(
            t.ln,
            z.st.pc as int,
            if t.a.plan.family is AllGather {
                0
            } else {
                2
            },
            j,
            j,
            0,
        ),
        store(t.ln, z.st.pc as int + 4, t.rank, j),
        z.log.len() + 3 == t.a.plan.write(t.rank, j),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 8,
        out.log.len() == z.log.len() + 4,
        z.log.is_prefix_of(out.log),
        recorded(out.log, t.a.plan.write(t.rank, j), Transfer::Store(j)),
        t.a.plan.family is TwoShotAllReduce ==> recorded(
            out.log,
            t.a.plan.read_shard(t.rank, j),
            Transfer::Gather(j),
        ),
{
    let op = if t.a.plan.family is AllGather {
        Transfer::Input(j, j)
    } else {
        Transfer::Gather(j)
    };
    let u = fetch(t, z, op, 0);
    let arch = t.a.layout.target;
    let b = t.a.result(j);
    lemma_result(t.a, j);
    assert(loaded(t.a, op) == b);
    lemma_widen(arch, b);
    lemma_copy(arch, b);
    let out = write(t, u, j, b * 65536);
    keep(u.log, out.log, z.log.len() as int + 1, op);
    chain(z.log, u.log, out.log);
    out
}

} // verus!
