//! Peer pointer tables and epoch exchange over committed system-scope accesses.
//! A peer launch uses the ordinary buffer ABI plus read-only tables. Each
//! directed mailbox has one writer, and each poll names a real acquire.
use super::general_contract;
use crate::coherence::sys::*;
use crate::effects::element;
use crate::launch::{CoreLaunch, CoreParamKind};
use crate::operational::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub open spec fn parameters_valid(s: &OpSpec, l: &CoreLaunch, rank_count: nat) -> bool {
    rank_count >= 2 && general_contract::parameters_valid_for_ranks(s, l, Some(rank_count))
}

/// Base address of rank `k`'s copy, read from the table at `table`.
pub open spec fn table_word(mem: Map<int, int>, table: int, k: int) -> int {
    word::spec_load_u64_le(mem, table + 8 * k)
}

/// Each initialized table word names an aligned buffer. The copies are
/// pairwise disjoint and none overlaps the table itself.
pub open spec fn table_bound(
    mem: Map<int, int>,
    table: int,
    bases: Seq<int>,
    extent: nat,
    align: nat,
) -> bool {
    &&& 0 <= table && table % 8 == 0 && table + 8 * bases.len() <= 18446744073709551616
    &&& spec_bytes_initialized(mem, table, 8 * bases.len())
    &&& align > 0
    &&& forall|k: int|
        0 <= k < bases.len() ==> {
            &&& table_word(mem, table, k) == #[trigger] bases[k]
            &&& 0 <= bases[k] && bases[k] % (align as int) == 0
            &&& bases[k] + extent <= 18446744073709551616
            &&& table + 8 * bases.len() <= bases[k] || bases[k] + extent <= table
        }
    &&& forall|j: int, k: int|
        0 <= j < k < bases.len() ==> #[trigger] bases[j] + extent <= #[trigger] bases[k] || bases[k]
            + extent <= bases[j]
}

pub open spec fn table_immutable(h: SysHistory, table: int, rank_count: nat) -> bool {
    forall|loc: SysLoc|
        present(h, loc) ==> {
            let e = (#[trigger] access(h, loc)).event;
            e.is_write ==> e.addr + e.width <= table || table + 8 * rank_count <= e.addr
        }
}

/// Binds a declared `CoreParamKind::PeerPtrTable` parameter to the exact byte
/// extent, alignment, rank count, per-rank base addresses and immutability of
/// its target symmetric buffer in `(s, inp)`.
#[verifier::opaque]
pub open spec fn param_table_bound(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx_per_rank: Seq<ThreadContext>,
    mem: Map<int, int>,
    h: SysHistory,
    param_id: u32,
    rank_count: nat,
) -> bool {
    &&& input_valid(s, inp)
    &&& parameters_valid(s, l, rank_count)
    &&& ctx_per_rank.len() == rank_count
    &&& (param_id as int) < l.params@.len()
    &&& l.params@[param_id as int].kind matches CoreParamKind::PeerPtrTable {
        buf_id,
        rank_count: rc,
    } && rc == rank_count && (buf_id as int) < s.domain.buffers@.len() && {
        let d = buffer_dtype_at(s, buf_id as int);
        let elem_bytes = element::width(d);
        let align = if general_contract::buffer_uses_tma(l, buf_id) {
            16nat
        } else {
            elem_bytes
        };
        let extent = (size(buffer_shape(s, inp, buf_id as int)) * elem_bytes) as nat;
        let bases = Seq::new(rank_count, |k: int| ctx_per_rank[k].params_u64[buf_id] as int);
        &&& element::transferable(d)
        &&& forall|k: int|
            0 <= k < rank_count ==> (#[trigger] ctx_per_rank[k]).params_u64.dom().contains(buf_id)
                && ctx_per_rank[k].params_u64.dom().contains(param_id)
        &&& forall|r: int|
            0 <= r < rank_count ==> {
                let table = (#[trigger] ctx_per_rank[r]).params_u64[param_id] as int;
                &&& table_bound(mem, table, bases, extent, align)
                &&& table_immutable(h, table, rank_count)
            }
    }
}

/// Seeing this epoch cannot be explained by the initial image.
pub open spec fn epoch_mailbox_clean(init: Map<int, int>, flag_addr: int, epoch: int) -> bool {
    &&& flag_addr % 4 == 0 && 0 <= flag_addr && flag_addr + 4 <= 18446744073709551616
    &&& 0 <= epoch <= u32::MAX
    &&& spec_bytes_initialized(init, flag_addr, 4)
    &&& spec_load_u32_le(init, flag_addr) != epoch
}

pub open spec fn is_release_u32(h: SysHistory, loc: SysLoc, addr: int, word: int) -> bool {
    let x = access(h, loc);
    &&& present(h, loc) && x.order == Some(true) && x.event.is_write
    &&& x.event.addr == addr && x.event.width == 4 && x.event.bytes == spec_u32_le_bytes(word)
}

pub open spec fn is_acquire_u32(h: SysHistory, loc: SysLoc, addr: int) -> bool {
    let x = access(h, loc);
    &&& present(h, loc) && x.order == Some(false) && !x.event.is_write
    &&& x.event.addr == addr && x.event.width == 4
}

pub open spec fn unique_epoch_release(
    h: SysHistory,
    sender: int,
    flag_addr: int,
    epoch: int,
    rel_loc: SysLoc,
) -> bool {
    &&& rel_loc.rank == sender && is_release_u32(h, rel_loc, flag_addr, epoch)
    &&& forall|other: SysLoc|
        present(h, other) && other != rel_loc && (#[trigger] access(h, other)).event.is_write
            ==> !byte_overlaps(access(h, other).event, access(h, rel_loc).event)
}

/// Sender `c` releases the mailbox for receiver `q` at `rel_of(c, q)`.
pub open spec fn all_ranks_released(
    h: SysHistory,
    rank_count: nat,
    flag_of: spec_fn(nat, nat) -> int,
    epoch: int,
    rel_of: spec_fn(nat, nat) -> SysLoc,
) -> bool {
    &&& rank_count >= 2 && h.len() == rank_count
    &&& forall|c: nat, q: nat|
        c < rank_count && q < rank_count && c != q ==> unique_epoch_release(
            h,
            c as int,
            flag_of(c, q),
            epoch,
            #[trigger] rel_of(c, q),
        )
}

/// Delivery is a device premise. From the pair's bound onward, the receiver's
/// recorded polls see at least the stamp of the sender's actual release, and
/// each receiver polls until it either observes `epoch` early or reaches the
/// common round.
pub open spec fn fair_poll_delivery(
    h: SysHistory,
    rank_count: nat,
    flag_of: spec_fn(nat, nat) -> int,
    epoch: int,
    rel_of: spec_fn(nat, nat) -> SysLoc,
    polls_of: spec_fn(nat, nat) -> Seq<SysLoc>,
    start: spec_fn(nat, nat) -> nat,
) -> bool {
    &&& all_ranks_released(h, rank_count, flag_of, epoch, rel_of)
    &&& forall|q: nat, c: nat, n: nat|
        q < rank_count && c < rank_count && q != c && n < polls_of(q, c).len() ==> {
            let loc = #[trigger] polls_of(q, c)[n as int];
            &&& loc.rank == q && is_acquire_u32(h, loc, flag_of(c, q))
            &&& n >= start(q, c) ==> access(h, loc).stamp >= access(h, rel_of(c, q)).stamp
        }
    &&& forall|q: nat, c: nat|
        #![trigger polls_of(q, c)]
        q < rank_count && c < rank_count && q != c ==> {
            ||| exists|k: nat|
                k < round(start, q, rank_count) && k < polls_of(q, c).len() && access(
                    h,
                    #[trigger] polls_of(q, c)[k as int],
                ).event.bytes == spec_u32_le_bytes(epoch)
            ||| round(start, q, rank_count) < polls_of(q, c).len()
        }
}

/// First poll round of rank `q` covered by the fairness bounds of ranks below `count`.
pub open spec fn round(start: spec_fn(nat, nat) -> nat, q: nat, count: nat) -> nat
    decreases count,
{
    if count == 0 {
        0
    } else {
        let rest = round(start, q, (count - 1) as nat);
        let own = start(q, (count - 1) as nat);
        if rest >= own {
            rest
        } else {
            own
        }
    }
}

/// Non-vacuous completion: every distinct rank pair `(q, c)` executes an actual
/// acquire poll within `round(start, q, rank_count)` that returns `epoch` and
/// synchronizes with rank `c`'s release.
pub open spec fn exchange_completes(
    h: SysHistory,
    rank_count: nat,
    epoch: int,
    rel_of: spec_fn(nat, nat) -> SysLoc,
    polls_of: spec_fn(nat, nat) -> Seq<SysLoc>,
    start: spec_fn(nat, nat) -> nat,
) -> bool {
    &&& rank_count >= 2 && h.len() == rank_count
    &&& forall|q: nat, c: nat|
        #![trigger polls_of(q, c)]
        q < rank_count && c < rank_count && q != c ==> polls_of(q, c).len() > 0 && exists|n: nat|
            n <= round(start, q, rank_count) && n < polls_of(q, c).len() && {
                let loc = #[trigger] polls_of(q, c)[n as int];
                &&& rel_of(c, q).rank == c && loc.rank == q
                &&& access(h, loc).event.bytes == spec_u32_le_bytes(epoch)
                &&& synchronizes(h, rel_of(c, q), loc)
            }
}

} // verus!
