//! System-scope publication and bounded polling. Every directed pair can
//! have a different number of initial-image reads before delivery.
use super::address::*;
use super::aggregate::*;
use super::cell::*;
use super::image::*;
use super::journal::*;
use super::program::*;
use super::trace::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub proof fn send(t: Thread, z: Prefix, q: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        pair(t.a.plan, t.rank, q),
        publish(t.ln, z.st.pc as int, t.a.plan, t.rank, q),
        z.log.len() + 1 == t.a.plan.release(t.rank, q),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 4,
        out.log.len() == z.log.len() + 2,
        z.log.is_prefix_of(out.log),
        recorded(out.log, z.log.len() as int + 1, Transfer::Publish(q)),
{
    let a = t.a;
    let p = a.plan;
    let key = a.flag(t.rank, q);
    let ptr = key.addr(&a.layout);
    lemma_cell(&a.layout, key);
    assert(key.offset(a.n()) == p.flag_offset(t.rank));
    assert(0 <= p.flag_offset(t.rank) < 32 * a.n());
    let u = resolve(t, z, 1, q, p.flag_offset(t.rank));
    assert(u.st.rd[3] == Some(ptr));
    lemma_init(a);
    let post = ThreadState {
        pc: u.st.pc + 1,
        mem: spec_store_u32_le(a.init(), ptr, p.epoch.word as int),
        ..u.st
    };
    let out = commit(t, u, u.st, post, Some(Transfer::Publish(q)));
    assert(z.log =~= out.log.take(z.log.len() as int));
    out
}

spec fn image(t: Thread, c: int, k: int) -> Map<int, int> {
    let a = t.a;
    if Transfer::Probe(c, k).fresh(a, t.rank) {
        spec_store_u32_le(a.init(), a.flag(c, t.rank).addr(&a.layout), a.plan.epoch.word as int)
    } else {
        a.init()
    }
}

proof fn readback(t: Thread, c: int, k: int)
    requires
        t.valid(),
        pair(t.a.plan, t.rank, c),
        0 <= k < 4,
    ensures
        ({
            let a = t.a;
            let m = image(t, c, k);
            let addr = a.flag(c, t.rank).addr(&a.layout);
            &&& spec_mem_well_formed(m)
            &&& spec_first_uninit_byte(m, addr, 4) == None
            &&& spec_mem_bytes_le(m, addr) == Transfer::Probe(c, k).bytes(a, t.rank)
            &&& spec_load_u32_le(m, addr) == if (a.delay)(t.rank as nat, c as nat) <= k {
                a.plan.epoch.word as int
            } else {
                a.prior as int
            }
        }),
{
    let a = t.a;
    let key = a.flag(c, t.rank);
    let addr = key.addr(&a.layout);
    lemma_init(a);
    lemma_cell(&a.layout, key);
    if Transfer::Probe(c, k).fresh(a, t.rank) {
        let m = image(t, c, k);
        let v = a.plan.epoch.word as int;
        crate::model_proofs::satisfaction::core::lemma_u32_store_readback(a.init(), addr, v);
        crate::model_proofs::operational_state::lemma_first_uninit_byte_none_iff_initialized(
            m,
            addr,
            4,
        );
        assert(spec_mem_bytes_le(m, addr) =~= spec_u32_le_bytes(v));
        assert forall|i: int| #[trigger] m.dom().contains(i) implies 0 <= i < 18446744073709551616
            && 0 <= m[i] < 256 by {
            if i < addr || i >= addr + 4 {
                assert(a.init().dom().contains(i));
            }
        }
    } else {
        lemma_image(a, key);
    }
}

proof fn acquire(t: Thread, z: Prefix, c: int, k: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        pair(t.a.plan, t.rank, c),
        0 <= k < 4,
        z.log.len() == t.a.plan.probe(t.rank, c, k),
        z.st.rd[3] == Some(t.a.flag(c, t.rank).addr(&t.a.layout)),
        z.st.pc < t.ln.len(),
        t.ln[z.st.pc as int] == inst(
            KernelInst::LdAcquireSysGlobalU32 { dst_r: r(2), addr_rd: rd(3) },
        ),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 1,
        out.log == z.push(Transfer::Probe(c, k)),
        out.st.r[3] == z.st.r[3],
        out.st.rd == z.st.rd,
        out.st.r[2] == Some(
            if (t.a.delay)(t.rank as nat, c as nat) <= k {
                t.a.plan.epoch.word as int
            } else {
                t.a.prior as int
            },
        ),
{
    let a = t.a;
    let key = a.flag(c, t.rank);
    let ptr = key.addr(&a.layout);
    lemma_cell(&a.layout, key);
    readback(t, c, k);
    let st = ThreadState { mem: image(t, c, k), ..z.st };
    let val = spec_load_u32_le(st.mem, ptr);
    let next = spec_with_pc(spec_set_r(st, 2, val), st.pc + 1);
    let op = Transfer::Probe(c, k);
    let event = (Entry { step: st.pc, kind: op }).access(a, t.rank).event;
    assert(word::spec_read(st, rd(3), 4, st.pc) == Ok((val, event)));
    commit(t, z, st, next, Some(op))
}

proof fn observe(t: Thread, z: Prefix, c: int, k: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        pair(t.a.plan, t.rank, c),
        0 <= k < 4,
        observation(t.ln, z.st.pc as int, k),
        z.log.len() == t.a.plan.probe(t.rank, c, k),
        z.st.rd[3] == Some(t.a.flag(c, t.rank).addr(&t.a.layout)),
        k > 0 ==> z.st.r[3] == Some(
            if (t.a.delay)(t.rank as nat, c as nat) < k {
                1int
            } else {
                0int
            },
        ),
    ensures
        out.ready(t),
        out.st.rd == z.st.rd,
        out.st.pc == z.st.pc + 3,
        out.log == z.push(Transfer::Probe(c, k)),
        k < 3 ==> out.st.r[3] == Some(
            if (t.a.delay)(t.rank as nat, c as nat) <= k {
                1int
            } else {
                0int
            },
        ),
{
    let u = acquire(t, z, c, k);
    let d = (t.a.delay)(t.rank as nat, c as nat);
    assert(d < 4);
    let v = silent(t, u, spec_set_p(u.st, 0, d <= k));
    assert(v.ready(t));
    let dst = if k == 3 {
        1u32
    } else {
        3u32
    };
    let bit = if d <= k {
        1int
    } else {
        0int
    };
    silent(t, v, spec_set_r(v.st, dst, bit))
}

proof fn probes(t: Thread, z: Prefix, c: int, pc: int, n: nat) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        pair(t.a.plan, t.rank, c),
        n <= 4,
        poll(t.ln, pc, t.a.plan, t.rank, c),
        z.st.pc == pc + 3,
        z.log.len() == t.a.plan.probe(t.rank, c, 0),
        z.st.rd[3] == Some(t.a.flag(c, t.rank).addr(&t.a.layout)),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 3 * n,
        out.st.rd == z.st.rd,
        z.log.is_prefix_of(out.log),
        out.log.len() == z.log.len() + n,
        0 < n < 4 ==> out.st.r[3] == Some(
            if (t.a.delay)(t.rank as nat, c as nat) < n {
                1int
            } else {
                0int
            },
        ),
        forall|k: int|
            0 <= k < n ==> #[trigger] recorded(
                out.log,
                t.a.plan.probe(t.rank, c, k),
                Transfer::Probe(c, k),
            ),
    decreases n,
{
    if n == 0 {
        return z;
    }
    let k = n - 1;
    let q = probes(t, z, c, pc, k as nat);
    assert(observation(t.ln, pc + 3 + 3 * k, k));
    let out = observe(t, q, c, k);
    assert(q.log =~= out.log.take(q.log.len() as int));
    chain(z.log, q.log, out.log);
    assert((t.a.delay)(t.rank as nat, c as nat) < 4);
    assert forall|i: int| 0 <= i < n implies #[trigger] recorded(
        out.log,
        t.a.plan.probe(t.rank, c, i),
        Transfer::Probe(c, i),
    ) by {
        if i < k {
            keep(q.log, out.log, t.a.plan.probe(t.rank, c, i), Transfer::Probe(c, i));
        }
    }
    out
}

pub proof fn receive(t: Thread, z: Prefix, c: int) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        pair(t.a.plan, t.rank, c),
        poll(t.ln, z.st.pc as int, t.a.plan, t.rank, c),
        z.log.len() + 1 == t.a.plan.probe(t.rank, c, 0),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 15,
        z.log.is_prefix_of(out.log),
        out.log.len() == z.log.len() + 5,
        forall|k: int|
            0 <= k < 4 ==> #[trigger] recorded(
                out.log,
                t.a.plan.probe(t.rank, c, k),
                Transfer::Probe(c, k),
            ),
{
    let p = t.a.plan;
    let key = t.a.flag(c, t.rank);
    lemma_cell(&t.a.layout, key);
    assert(key.offset(t.a.n()) == p.flag_offset(c));
    assert(0 <= p.flag_offset(c) < 32 * t.a.n());
    let q = resolve(t, z, 1, t.rank, p.flag_offset(c));
    let u = probes(t, q, c, z.st.pc as int, 4);
    assert(z.log =~= q.log.take(z.log.len() as int));
    chain(z.log, q.log, u.log);
    u
}

} // verus!
