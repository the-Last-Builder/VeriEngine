//! Replay the prologue and every indirect address calculation. Register 3
//! holds the selected table word, then the displaced address.
use super::cell::*;
use super::image::*;
use super::journal::*;
use super::program::*;
use super::trace::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

proof fn tables(t: Thread, count: nat) -> (z: Prefix)
    requires
        t.valid(),
        count <= 3,
    ensures
        z.valid(t),
        z.st.pc == count,
        z.log.len() == 0,
        forall|i: int| 0 <= i < count ==> #[trigger] z.st.rd[i] == Some(t.a.layout.addr(i)),
    decreases count,
{
    if count == 0 {
        return start(t);
    }
    let i = count - 1;
    let p = tables(t, i as nat);
    let base = t.a.layout.addr(i);
    assert(t.ln[i] == inst(
        verikernel_model::ir::KernelInst::LoadParamU64 { dst_rd: rd(i), param_id: (3 + i) as u32 },
    ));
    assert(t.ctx().params_u64[(3 + i) as u32] == base);
    let z = silent(t, p, spec_set_rd(p.st, i as u32, base));
    assert forall|j: int| 0 <= j < count implies #[trigger] z.st.rd[j] == Some(
        t.a.layout.addr(j),
    ) by {
        if j < i {
            assert(z.st.rd[j] == p.st.rd[j]);
        }
    }
    z
}

pub proof fn prologue(t: Thread) -> (z: Prefix)
    requires
        t.valid(),
    ensures
        z.ready(t),
        z.st.pc == 5,
        z.log.len() == 0,
{
    let p = tables(t, 3);
    let q = silent(t, p, spec_set_r(p.st, 0, t.a.plan.epoch.word as int));
    assert(q.valid(t));
    silent(t, q, spec_set_r(q.st, 1, 1))
}

proof fn lookup(t: Thread, z: Prefix, b: int, k: int, off: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= b < 3,
        0 <= k < t.a.n(),
        address(t.ln, z.st.pc as int, b, k, off),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 2,
        out.st.f == z.st.f,
        out.st.rd[3] == Some(t.a.layout.base(b, k)),
        out.log == z.log.push(Entry { kind: Transfer::Table(b, k), step: z.st.pc + 1 }),
{
    let a = t.a;
    let l = a.layout;
    let key = Cell::Table(b, k);
    let ptr = key.addr(&l);
    lemma_cell(&l, key);
    assert(z.st.rd[b] == Some(l.addr(b)));
    assert(spec_wrap64(l.addr(b) + 8 * k) == ptr);
    let q = silent(t, z, spec_set_rd(z.st, 3, ptr));
    assert(q.ready(t));
    lemma_init(a);
    lemma_image(a, key);
    let op = Transfer::Table(b, k);
    let st = q.st;
    let post = spec_with_pc(spec_set_rd(st, 3, l.base(b, k)), st.pc + 1);
    let x = (Entry { step: st.pc, kind: op }).access(a, t.rank);
    assert(word::spec_address(st, rd(3), 8) == Ok(ptr));
    assert(word::spec_read(st, rd(3), 8, st.pc) == Ok((l.base(b, k), x.event)));
    assert(spec_step(t.ln, t.ctx(), st) == StepOutcome::Next(post));
    commit(t, q, st, post, Some(op))
}

pub proof fn resolve(t: Thread, z: Prefix, b: int, k: int, off: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        0 <= b < 3,
        0 <= k < t.a.n(),
        0 <= off < super::layout::extent(t.a.n(), b),
        address(t.ln, z.st.pc as int, b, k, off),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 3,
        out.st.f == z.st.f,
        out.st.rd[3] == Some(t.a.layout.base(b, k) + off),
        out.log == z.log.push(Entry { kind: Transfer::Table(b, k), step: z.st.pc + 1 }),
{
    let q = lookup(t, z, b, k, off);
    let addr = t.a.layout.base(b, k) + off;
    super::layout::lemma_buffer(&t.a.layout, b, k);
    assert(spec_wrap64(addr) == addr);
    silent(t, q, spec_set_rd(q.st, 3, addr))
}

} // verus!
