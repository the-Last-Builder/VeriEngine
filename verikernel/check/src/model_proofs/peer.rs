//! Causal visibility and delivery of peer mailboxes in a system history.
use verikernel_model::coherence::sys::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::peer::*;
use vstd::prelude::*;

verus! {

/// Join the two paths at their common event, keeping it exactly once.
pub proof fn lemma_hb_trans(
    h: SysHistory,
    threads: nat,
    barriers: CtaBarStep,
    a: SysLoc,
    b: SysLoc,
    c: SysLoc,
)
    requires
        hb(h, threads, barriers, a, b),
        hb(h, threads, barriers, b, c),
    ensures
        hb(h, threads, barriers, a, c),
        present(h, a) && present(h, c),
{
    let left = choose|p: Seq<SysLoc>| #[trigger]
        valid_hb_path(h, threads, barriers, p) && p[0] == a && p[p.len() - 1] == b;
    let right = choose|p: Seq<SysLoc>| #[trigger]
        valid_hb_path(h, threads, barriers, p) && p[0] == b && p[p.len() - 1] == c;
    let join = left.len() - 1;
    let path = left.drop_last() + right;
    assert(path[join] == left[join]);
    assert forall|m: int| 0 <= m < path.len() implies {
        &&& present(h, #[trigger] path[m])
        &&& m + 1 < path.len() ==> direct_edge(h, threads, barriers, path[m], path[m + 1])
    } by {
        if m < join {
            assert(path[m] == left[m] && path[m + 1] == left[m + 1]);
        } else {
            assert(path[m] == right[m - join]);
            if m + 1 < path.len() {
                assert(path[m + 1] == right[m - join + 1]);
            }
        }
    }
    assert(valid_hb_path(h, threads, barriers, path));
    assert(path[0] == a && path[path.len() - 1] == c);
}

proof fn lemma_sync_hb(run: SysExecution, rel: SysLoc, acq: SysLoc)
    requires
        synchronizes(run.h, rel, acq),
    ensures
        hb(run.h, run.threads, run.barriers, rel, acq),
{
    let path = seq![rel, acq];
    assert forall|m: int| 0 <= m < path.len() implies {
        &&& present(run.h, #[trigger] path[m])
        &&& m + 1 < path.len() ==> direct_edge(
            run.h,
            run.threads,
            run.barriers,
            path[m],
            path[m + 1],
        )
    } by {
        assert(m == 0 || m == 1);
    }
    assert(valid_hb_path(run.h, run.threads, run.barriers, path));
}

/// A noninitial poll must read the sole write to this mailbox.
proof fn lemma_poll_source(run: SysExecution, addr: int, epoch: int, rel: SysLoc, acq: SysLoc)
    requires
        reads_from(run.h, run.init),
        unique_epoch_release(run.h, rel.rank, addr, epoch, rel),
        is_acquire_u32(run.h, acq, addr),
        !(acq.rank == rel.rank && acq.thread == rel.thread),
        access(run.h, acq).stamp > 0,
    ensures
        access(run.h, acq).event.bytes == spec_u32_le_bytes(epoch),
        synchronizes(run.h, rel, acq),
{
    let h = run.h;
    let src = choose|w: SysLoc| write_source(h, acq, w);
    assert(byte_overlaps(access(h, src).event, access(h, rel).event));
    assert(src == rel);
}

/// Equal bytes would decode to the same word even when the map contains
/// integers outside the byte range.
proof fn lemma_clean_bytes(mem: Map<int, int>, addr: int, epoch: int)
    requires
        epoch_mailbox_clean(mem, addr, epoch),
    ensures
        spec_access_bytes(mem, addr, 4) != spec_u32_le_bytes(epoch),
{
    let bytes = spec_u32_le_bytes(epoch);
    if spec_mem_bytes_le(mem, addr) == bytes {
        assert(bytes[0] == mem[addr] % 256);
        assert(bytes[1] == mem[addr + 1] % 256);
        assert(bytes[2] == mem[addr + 2] % 256);
        assert(bytes[3] == mem[addr + 3] % 256);
        super::satisfaction::core::lemma_u32_store_readback(mem, addr, epoch);
        let stored = spec_store_u32_le(mem, addr, epoch);
        assert(spec_load_u32_le(mem, addr) == spec_load_u32_le(stored, addr));
    }
}

pub proof fn lemma_epoch_acquire_synchronizes(
    run: SysExecution,
    sender: int,
    flag_addr: int,
    epoch: int,
    rel: SysLoc,
    acq: SysLoc,
)
    requires
        execution_consistent(run),
        epoch_mailbox_clean(run.init, flag_addr, epoch),
        unique_epoch_release(run.h, sender, flag_addr, epoch, rel),
        is_acquire_u32(run.h, acq, flag_addr),
        !(acq.rank == rel.rank && acq.thread == rel.thread),
        access(run.h, acq).event.bytes == spec_u32_le_bytes(epoch),
    ensures
        synchronizes(run.h, rel, acq),
        hb(run.h, run.threads, run.barriers, rel, acq),
{
    lemma_clean_bytes(run.init, flag_addr, epoch);
    assert(access(run.h, acq).stamp > 0);
    lemma_poll_source(run, flag_addr, epoch, rel, acq);
    lemma_sync_hb(run, rel, acq);
}

/// Earlier writes may exist. The payload is the last write in coherence order.
pub proof fn lemma_payload_visible_across_epoch(
    run: SysExecution,
    w: SysLoc,
    rel: SysLoc,
    acq: SysLoc,
    r: SysLoc,
)
    requires
        execution_consistent(run),
        access(run.h, w).event.is_write && !access(run.h, r).event.is_write,
        same_cell(access(run.h, w).event, access(run.h, r).event),
        hb(run.h, run.threads, run.barriers, w, rel),
        synchronizes(run.h, rel, acq),
        hb(run.h, run.threads, run.barriers, acq, r),
        forall|other: SysLoc|
            present(run.h, other) && (#[trigger] access(run.h, other)).event.is_write && same_cell(
                access(run.h, w).event,
                access(run.h, other).event,
            ) ==> access(run.h, other).stamp <= access(run.h, w).stamp,
    ensures
        access(run.h, r).event.bytes == access(run.h, w).event.bytes,
{
    let h = run.h;
    lemma_sync_hb(run, rel, acq);
    lemma_hb_trans(h, run.threads, run.barriers, w, rel, acq);
    lemma_hb_trans(h, run.threads, run.barriers, w, acq, r);
    assert(0 < access(h, w).stamp <= access(h, r).stamp);
    let src = choose|x: SysLoc| write_source(h, r, x);
    assert(access(h, src).stamp == access(h, w).stamp);
    assert(src == w);
}

proof fn lemma_round_bounds(start: spec_fn(nat, nat) -> nat, q: nat, count: nat, c: nat)
    requires
        c < count,
    ensures
        round(start, q, count) >= start(q, c),
    decreases count,
{
    if c < count - 1 {
        lemma_round_bounds(start, q, (count - 1) as nat, c);
    }
}

pub proof fn lemma_exchange_completes(
    run: SysExecution,
    flag_of: spec_fn(nat, nat) -> int,
    epoch: int,
    rel_of: spec_fn(nat, nat) -> SysLoc,
    polls_of: spec_fn(nat, nat) -> Seq<SysLoc>,
    start: spec_fn(nat, nat) -> nat,
)
    requires
        execution_consistent(run),
        forall|c: nat, q: nat|
            c < run.h.len() && q < run.h.len() && c != q ==> epoch_mailbox_clean(
                run.init,
                #[trigger] flag_of(c, q),
                epoch,
            ),
        fair_poll_delivery(run.h, run.h.len(), flag_of, epoch, rel_of, polls_of, start),
    ensures
        exchange_completes(run.h, run.h.len(), epoch, rel_of, polls_of, start),
{
    let h = run.h;
    let count = h.len();
    assert forall|q: nat, c: nat|
        #![trigger polls_of(q, c)]
        q < count && c < count && q != c implies polls_of(q, c).len() > 0 && exists|n: nat|
        n <= round(start, q, count) && n < polls_of(q, c).len() && {
            let loc = #[trigger] polls_of(q, c)[n as int];
            &&& access(h, loc).event.bytes == spec_u32_le_bytes(epoch)
            &&& synchronizes(h, rel_of(c, q), loc)
        } by {
        let rel = rel_of(c, q);
        let bound = round(start, q, count);
        if exists|k: nat|
            k < bound && k < polls_of(q, c).len() && access(
                h,
                #[trigger] polls_of(q, c)[k as int],
            ).event.bytes == spec_u32_le_bytes(epoch) {
            let k = choose|k: nat|
                k < bound && k < polls_of(q, c).len() && access(
                    h,
                    #[trigger] polls_of(q, c)[k as int],
                ).event.bytes == spec_u32_le_bytes(epoch);
            let loc = polls_of(q, c)[k as int];
            lemma_epoch_acquire_synchronizes(run, c as int, flag_of(c, q), epoch, rel, loc);
            assert(k <= bound && k < polls_of(q, c).len());
            assert(access(h, loc).event.bytes == spec_u32_le_bytes(epoch) && synchronizes(
                h,
                rel,
                loc,
            ));
        } else {
            lemma_round_bounds(start, q, count, c);
            let loc = polls_of(q, c)[bound as int];
            assert(0 < access(h, rel).stamp <= access(h, loc).stamp);
            lemma_poll_source(run, flag_of(c, q), epoch, rel, loc);
            assert(bound <= bound && bound < polls_of(q, c).len());
            assert(access(h, loc).event.bytes == spec_u32_le_bytes(epoch) && synchronizes(
                h,
                rel,
                loc,
            ));
        }
    }
}

} // verus!
