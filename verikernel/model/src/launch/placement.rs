//! Static byte arrays and the fetched `mov.u32` of a shared symbol. The author
//! charges alignment before each declaration. That accounting supplies one
//! witness, not a linker order or an assumption about the CTA address origin.
use super::*;
use crate::encoding::*;
use crate::hardware::*;
use crate::ir::*;
use crate::operational::*;
use crate::satisfaction::*;
use crate::warp::matrix::SharedRange;
use crate::warp::rounds::*;
use crate::warp::*;

pub mod alignment;
mod controls;
pub mod descriptor;
pub mod matrix;

verus! {

pub open spec fn sizes(l: &CoreLaunch) -> Seq<nat> {
    l.shared_regions@.map_values(|d: CoreSharedDecl| d.count as nat)
}

pub open spec fn align16(n: nat) -> nat {
    ((n + 15) / 16) * 16
}

/// End of the first `n` declarations, without trailing padding. All additions
/// (including alignment) precede comparison to the launch's bounded quantities.
pub open spec fn declared_bytes(bytes: Seq<nat>, n: nat) -> nat
    decreases n,
{
    if n == 0 || n > bytes.len() {
        0
    } else {
        align16(declared_bytes(bytes, (n - 1) as nat)) + bytes[n - 1]
    }
}

pub open spec fn static_shared(l: &CoreLaunch) -> bool {
    let ds = l.shared_regions@;
    &&& l.dynamic_smem_bytes == 0
    &&& l.static_smem_bytes == declared_bytes(sizes(l), ds.len())
    &&& l.static_smem_bytes <= l.max_smem_limit <= spec_hw_profile(
        l.target_arch,
    ).caps.max_smem_bytes
    &&& forall|i: int|
        0 <= i < ds.len() ==> {
            let d = #[trigger] ds[i];
            &&& !d.is_extern && d.elem_kind == SharedElemKind::B8
            &&& d.elem_bytes == 1 && d.count > 0 && d.align_bytes == 16
            &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
            &&& forall|k: int|
                0 <= k < l.params@.len() ==> (#[trigger] l.params@[k]).name@ != d.name@
        }
    &&& forall|i: int, j: int|
        #![trigger ds[i], ds[j]]
        0 <= i < j < ds.len() ==> ds[i].region_id != ds[j].region_id && ds[i].name@ != ds[j].name@
}

/// Offset slots follow the declaration table, not region IDs. `origin` is an
/// absolute byte address; the resource ceiling limits relative offsets only.
pub ghost struct Placement {
    pub origin: u32,
    pub offsets: Seq<nat>,
}

pub open spec fn fits(bytes: Seq<nat>, limit: u32, p: Placement) -> bool {
    let o = p.offsets;
    &&& o.len() == bytes.len() && p.origin % 16 == 0
    &&& forall|i: int|
        0 <= i < bytes.len() ==> {
            let a = #[trigger] o[i];
            &&& a % 16 == 0 && a + bytes[i] <= limit
            &&& p.origin + a + bytes[i] <= 4294967296
        }
    &&& forall|i: int, j: int|
        #![trigger o[i], o[j]]
        0 <= i < j < bytes.len() ==> o[i] + bytes[i] <= o[j] || o[j] + bytes[j] <= o[i]
}

pub open spec fn admissible(l: &CoreLaunch, p: Placement) -> bool {
    static_shared(l) && fits(sizes(l), l.max_smem_limit, p)
}

proof fn prefix_bound(bytes: Seq<nat>, i: nat, n: nat)
    requires
        i < n <= bytes.len(),
    ensures
        align16(declared_bytes(bytes, i)) + bytes[i as int] <= declared_bytes(bytes, n),
    decreases n,
{
    if i + 1 < n {
        prefix_bound(bytes, i, (n - 1) as nat);
    }
}

/// The declared footprint fits at any aligned origin with that many bytes
/// left. In particular, origin zero always witnesses existence.
pub proof fn lemma_placement(l: &CoreLaunch, origin: u32) -> (p: Placement)
    requires
        static_shared(l),
        origin % 16 == 0,
        origin + l.static_smem_bytes <= 4294967296,
    ensures
        admissible(l, p),
        p.origin == origin,
{
    let bytes = sizes(l);
    let o = Seq::new(bytes.len(), |i: int| align16(declared_bytes(bytes, i as nat)));
    assert forall|i: int| 0 <= i < bytes.len() implies {
        let a = #[trigger] o[i];
        &&& a % 16 == 0 && a + bytes[i] <= l.max_smem_limit
        &&& origin + a + bytes[i] <= 4294967296
    } by {
        prefix_bound(bytes, i as nat, bytes.len());
    }
    assert forall|i: int, j: int| #![trigger o[i], o[j]] 0 <= i < j < bytes.len() implies o[i]
        + bytes[i] <= o[j] by {
        prefix_bound(bytes, i as nat, j as nat);
    }
    Placement { origin, offsets: o }
}

pub proof fn lemma_exists(l: &CoreLaunch)
    requires
        static_shared(l),
    ensures
        exists|p: Placement| admissible(l, p),
{
    let p = lemma_placement(l, 0);
    assert(admissible(l, p));
}

pub open spec fn names(ds: Seq<CoreSharedDecl>, id: u32, i: int) -> bool {
    0 <= i < ds.len() && ds[i].region_id == id
}

/// A missing symbol or an invalid placement binds nothing. The cast is exact
/// because the declaration has at least one byte and its entire interval fits.
pub open spec fn binding(l: &CoreLaunch, p: Placement, id: u32) -> Option<SharedRange> {
    let ds = l.shared_regions@;
    if admissible(l, p) && (exists|i: int| names(ds, id, i)) {
        let i = choose|i: int| names(ds, id, i);
        Some(SharedRange { base: (p.origin + p.offsets[i]) as u32, bytes: sizes(l)[i] })
    } else {
        None
    }
}

proof fn lookup(l: &CoreLaunch, i: int, k: int)
    requires
        static_shared(l),
        0 <= k <= i < l.shared_regions@.len(),
    ensures
        spec_find_shared_rec(l.shared_regions@, l.shared_regions@[i].region_id, k) == Some(
            l.shared_regions@[i],
        ),
    decreases i - k,
{
    if k < i {
        lookup(l, i, k + 1);
    }
}

/// Bind the very declaration used by the canonical instruction encoder.
pub proof fn lemma_binding(l: &CoreLaunch, p: Placement, i: int) -> (r: SharedRange)
    requires
        admissible(l, p),
        0 <= i < l.shared_regions@.len(),
    ensures
        ({
            let d = l.shared_regions@[i];
            &&& spec_find_shared_decl(l, d.region_id) == Some(d)
            &&& binding(l, p, d.region_id) == Some(r)
            &&& r.base == p.origin + p.offsets[i] && r.base % 16 == 0
            &&& r.bytes == d.count && r.bytes == d.elem_bytes * d.count && r.bytes > 0
            &&& p.offsets[i] + r.bytes <= l.max_smem_limit
            &&& r.base + r.bytes <= 4294967296
        }),
{
    let ds = l.shared_regions@;
    let id = ds[i].region_id;
    lookup(l, i, 0);
    assert(names(ds, id, i));
    let j = choose|j: int| names(ds, id, j);
    assert(ds[j].region_id == id);
    assert(i == j);
    assert(p.origin + p.offsets[i] + sizes(l)[i] <= 4294967296);
    SharedRange { base: (p.origin + p.offsets[i]) as u32, bytes: sizes(l)[i] }
}

pub proof fn lemma_bound_region(l: &CoreLaunch, p: Placement, id: u32, r: SharedRange) -> (i: int)
    requires
        binding(l, p, id) == Some(r),
    ensures
        admissible(l, p),
        0 <= i < l.shared_regions@.len() && l.shared_regions@[i].region_id == id,
        spec_find_shared_decl(l, id) == Some(l.shared_regions@[i]),
        r.base == p.origin + p.offsets[i] && r.base % 16 == 0,
        r.bytes == l.shared_regions@[i].count && r.bytes > 0,
        r.base + r.bytes <= 4294967296,
{
    let i = choose|i: int| names(l.shared_regions@, id, i);
    lemma_binding(l, p, i);
    i
}

pub proof fn lemma_disjoint(
    l: &CoreLaunch,
    p: Placement,
    a: u32,
    b: u32,
    x: SharedRange,
    y: SharedRange,
)
    requires
        a != b,
        binding(l, p, a) == Some(x),
        binding(l, p, b) == Some(y),
    ensures
        x.base + x.bytes <= y.base || y.base + y.bytes <= x.base,
{
    let i = lemma_bound_region(l, p, a, x);
    let j = lemma_bound_region(l, p, b, y);
    assert(i != j);
    assert(sizes(l)[i] == x.bytes && sizes(l)[j] == y.bytes);
}

/// A local transition on the supplied reached snapshot. Actual participation
/// at one dynamic visit remains the caller's obligation; PCs alone cannot prove it.
pub open spec fn smem_base_step(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
) -> Option<WarpState> {
    if !participants(contexts) || contexts[0].target_arch != l.target_arch || !full(pre)
        || !warp_ready(lines, pre.threads) {
        None
    } else {
        match lines[pre.threads[0].pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r, region_id } } => {
                match binding(l, p, region_id) {
                    Some(r) if forall|k: int|
                        0 <= k < 32 ==> dst_r.id < (#[trigger] pre.threads[k]).r.len() => {
                        let threads = Seq::new(
                            32,
                            |k: int|
                                {
                                    let s = pre.threads[k];
                                    spec_with_pc(spec_set_r(s, dst_r.id, r.base as int), s.pc + 1)
                                },
                        );
                        Some(WarpState { threads, ..pre })
                    },
                    _ => None,
                }
            },
            _ => None,
        }
    }
}

/// Progress and exact frame for every placement, without assuming a successful
/// step. This instruction reads no shared data and emits no memory event.
pub proof fn lemma_smem_base(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    i: int,
    dst: Reg32,
) -> (post: WarpState)
    requires
        admissible(l, p),
        0 <= i < l.shared_regions@.len(),
        participants(contexts),
        contexts[0].target_arch == l.target_arch,
        full(pre),
        warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SmemBase { dst_r: dst, region_id: l.shared_regions@[i].region_id },
        }),
        forall|k: int| 0 <= k < 32 ==> dst.id < (#[trigger] pre.threads[k]).r.len(),
    ensures
        smem_base_step(l, p, lines, contexts, pre) == Some(post),
        full(post),
        post.ideals == pre.ideals && post.traces == pre.traces,
        pre.threads[0].pc + 1 < lines.len() ==> warp_ready(lines, post.threads),
        forall|k: int|
            0 <= k < 32 ==> {
                let s = pre.threads[k];
                let t = #[trigger] post.threads[k];
                let address = p.origin + p.offsets[i];
                &&& t == spec_with_pc(spec_set_r(s, dst.id, address), s.pc + 1)
                &&& spec_current_r(t, dst) == Ok(address)
                &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
                &&& t.pc == s.pc + 1 && t.mem == s.mem && t.scalar_ordinal == s.scalar_ordinal
            },
{
    let r = lemma_binding(l, p, i);
    let post = smem_base_step(l, p, lines, contexts, pre)->Some_0;
    assert forall|k: int| 0 <= k < 32 implies spec_state_well_formed(
        #[trigger] post.threads[k],
    ) by {
        let s = pre.threads[k];
        let t = post.threads[k];
        assert(s.pc == pre.threads[0].pc);
        assert forall|j: int| 0 <= j < t.r.len() implies match #[trigger] t.r[j] {
            Some(v) => 0 <= v < 4294967296,
            None => true,
        } by {
            if j != dst.id {
                assert(t.r[j] == s.r[j]);
            }
        }
    }
    post
}

} // verus!
