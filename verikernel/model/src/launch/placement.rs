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

pub open spec fn elem_kind_bytes(kind: SharedElemKind) -> nat {
    match kind {
        SharedElemKind::B8 => 1,
        SharedElemKind::B64 => 8,
        SharedElemKind::F32 => 4,
        SharedElemKind::U32 => 4,
    }
}

pub open spec fn align_valid(align_bytes: u32) -> bool {
    align_bytes == 16 || align_bytes == 32 || align_bytes == 64 || align_bytes == 128 || align_bytes
        == 256 || align_bytes == 512 || align_bytes == 1024
}

pub open spec fn align_up(n: nat, align: nat) -> nat
    recommends
        align > 0,
{
    if align == 0 {
        n
    } else {
        ((((n + align - 1) as int) / (align as int)) * (align as int)) as nat
    }
}

/// Byte extent of one declared shared region. An `.extern .shared` arena
/// uses the launch's runtime `dynamic_smem_bytes` extent.
pub open spec fn region_bytes(l: &CoreLaunch, d: CoreSharedDecl) -> nat {
    if d.is_extern {
        l.dynamic_smem_bytes as nat
    } else {
        (d.elem_bytes as nat) * (d.count as nat)
    }
}

/// Aligned byte footprint of static (non-extern) shared declarations in order.
pub open spec fn static_declared_bytes(ds: Seq<CoreSharedDecl>, n: nat) -> nat
    decreases n,
{
    if n == 0 || n > ds.len() {
        0
    } else {
        let prev = static_declared_bytes(ds, (n - 1) as nat);
        let d = ds[n - 1];
        if d.is_extern {
            prev
        } else {
            align_up(prev, d.align_bytes as nat) + (d.elem_bytes as nat) * (d.count as nat)
        }
    }
}

/// Alignment of the `.extern .shared` declaration, if one appears in the prefix `ds[..n]`.
pub open spec fn extern_align_of(ds: Seq<CoreSharedDecl>, n: nat) -> nat
    decreases n,
{
    if n == 0 || n > ds.len() {
        0
    } else if ds[n - 1].is_extern {
        ds[n - 1].align_bytes as nat
    } else {
        extern_align_of(ds, (n - 1) as nat)
    }
}

pub open spec fn has_extern_region(ds: Seq<CoreSharedDecl>) -> bool {
    exists|i: int| 0 <= i < ds.len() && (#[trigger] ds[i]).is_extern
}

/// Combined aligned footprint placing all static declarations first, followed
/// by the optional `.extern .shared` dynamic arena aligned after the static area.
pub open spec fn declared_total_bytes(l: &CoreLaunch) -> nat {
    let ds = l.shared_regions@;
    let static_end = static_declared_bytes(ds, ds.len());
    if has_extern_region(ds) {
        align_up(static_end, extern_align_of(ds, ds.len())) + (l.dynamic_smem_bytes as nat)
    } else {
        static_end
    }
}

/// Shared-memory launch contract supporting static regions alongside an optional
/// `.extern .shared` dynamic arena within `l.max_smem_limit <= hw.caps.max_smem_bytes`.
#[verifier::opaque]
pub open spec fn general_shared(l: &CoreLaunch) -> bool {
    let ds = l.shared_regions@;
    &&& (l.static_smem_bytes as nat) + (l.dynamic_smem_bytes as nat) <= (l.max_smem_limit as nat)
    &&& l.max_smem_limit <= spec_hw_profile(l.target_arch).caps.max_smem_bytes
    &&& l.static_smem_bytes as nat == static_declared_bytes(ds, ds.len())
    &&& declared_total_bytes(l) <= (l.max_smem_limit as nat)
    &&& forall|i: int|
        0 <= i < ds.len() ==> {
            let d = #[trigger] ds[i];
            &&& align_valid(d.align_bytes)
            &&& d.elem_bytes as nat == elem_kind_bytes(d.elem_kind)
            &&& if d.is_extern {
                d.elem_kind == SharedElemKind::B8 && d.count <= l.dynamic_smem_bytes
                    && l.dynamic_smem_bytes > 0
            } else {
                d.count > 0
            }
            &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
            &&& forall|k: int|
                0 <= k < l.params@.len() ==> (#[trigger] l.params@[k]).name@ != d.name@
        }
    &&& forall|i: int, j: int|
        #![trigger ds[i], ds[j]]
        0 <= i < j < ds.len() ==> {
            &&& ds[i].region_id != ds[j].region_id
            &&& ds[i].name@ != ds[j].name@
            &&& !(ds[i].is_extern && ds[j].is_extern)
        }
}

pub open spec fn general_fits(l: &CoreLaunch, p: Placement) -> bool {
    let ds = l.shared_regions@;
    let o = p.offsets;
    &&& o.len() == ds.len() && p.origin % 16 == 0
    &&& forall|i: int|
        0 <= i < ds.len() ==> {
            let a = #[trigger] o[i];
            let bytes = region_bytes(l, ds[i]);
            &&& ((p.origin as int) + (a as int)) % (ds[i].align_bytes as int) == 0
            &&& a + bytes <= l.max_smem_limit
            &&& p.origin + a + bytes <= 4294967296
        }
    &&& forall|i: int, j: int|
        #![trigger o[i], o[j]]
        0 <= i < j < ds.len() ==> o[i] + region_bytes(l, ds[i]) <= o[j] || o[j] + region_bytes(
            l,
            ds[j],
        ) <= o[i]
}

pub open spec fn general_admissible(l: &CoreLaunch, p: Placement) -> bool {
    general_shared(l) && general_fits(l, p)
}

pub open spec fn general_binding(l: &CoreLaunch, p: Placement, id: u32) -> Option<SharedRange> {
    let ds = l.shared_regions@;
    if general_admissible(l, p) && (exists|i: int| names(ds, id, i)) {
        let i = choose|i: int| names(ds, id, i);
        Some(SharedRange { base: (p.origin + p.offsets[i]) as u32, bytes: region_bytes(l, ds[i]) })
    } else {
        None
    }
}

proof fn lemma_align_up_props(n: nat, align: nat)
    requires
        align > 0,
    ensures
        align_up(n, align) >= n,
        align_up(n, align) % align == 0,
{
    let q = ((n + align - 1) as int) / (align as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod((n + align - 1) as int, align as int);
    vstd::arithmetic::div_mod::lemma_mod_bound((n + align - 1) as int, align as int);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q, align as int);
}

proof fn static_prefix_bound(ds: Seq<CoreSharedDecl>, i: nat, n: nat)
    requires
        i < n <= ds.len(),
        forall|k: int| 0 <= k < ds.len() ==> (#[trigger] ds[k]).align_bytes > 0,
    ensures
        static_declared_bytes(ds, i) <= static_declared_bytes(ds, n),
        !ds[i as int].is_extern ==> align_up(
            static_declared_bytes(ds, i),
            ds[i as int].align_bytes as nat,
        ) + (ds[i as int].elem_bytes as nat) * (ds[i as int].count as nat) <= static_declared_bytes(
            ds,
            n,
        ),
    decreases n,
{
    let prev = static_declared_bytes(ds, (n - 1) as nat);
    let last = ds[n - 1];
    if !last.is_extern {
        lemma_align_up_props(prev, last.align_bytes as nat);
    }
    if i + 1 < n {
        static_prefix_bound(ds, i, (n - 1) as nat);
    }
}

proof fn lemma_extern_align_unique(ds: Seq<CoreSharedDecl>, k: int, n: nat)
    requires
        0 <= k < n <= ds.len(),
        ds[k].is_extern,
        forall|i: int, j: int|
            #![trigger ds[i], ds[j]]
            0 <= i < j < ds.len() ==> !(ds[i].is_extern && ds[j].is_extern),
    ensures
        extern_align_of(ds, n) == ds[k].align_bytes as nat,
    decreases n,
{
    if k < n - 1 {
        assert(!ds[n - 1].is_extern);
        lemma_extern_align_unique(ds, k, (n - 1) as nat);
    }
}

/// Constructive origin-zero placement proving that `general_shared(l)` admits
/// at least one disjoint, properly aligned static-first + dynamic shared layout.
pub proof fn lemma_general_placement(l: &CoreLaunch) -> (p: Placement)
    requires
        general_shared(l),
    ensures
        general_admissible(l, p),
        p.origin == 0,
{
    reveal(general_shared);
    let ds = l.shared_regions@;
    let static_end = static_declared_bytes(ds, ds.len());
    let o = Seq::new(
        ds.len(),
        |i: int|
            if ds[i].is_extern {
                align_up(static_end, ds[i].align_bytes as nat)
            } else {
                align_up(static_declared_bytes(ds, i as nat), ds[i].align_bytes as nat)
            },
    );
    assert(forall|k: int| 0 <= k < ds.len() ==> (#[trigger] ds[k]).align_bytes > 0);
    assert forall|i: int| 0 <= i < ds.len() implies {
        let a = #[trigger] o[i];
        let bytes = region_bytes(l, ds[i]);
        &&& a % (ds[i].align_bytes as nat) == 0
        &&& a + bytes <= l.max_smem_limit
        &&& a + bytes <= 4294967296
    } by {
        let align = ds[i].align_bytes as nat;
        if ds[i].is_extern {
            lemma_align_up_props(static_end, align);
            assert(has_extern_region(ds));
            lemma_extern_align_unique(ds, i, ds.len());
            assert(o[i] + region_bytes(l, ds[i]) == declared_total_bytes(l));
        } else {
            lemma_align_up_props(static_declared_bytes(ds, i as nat), align);
            static_prefix_bound(ds, i as nat, ds.len());
            if has_extern_region(ds) {
                let k = choose|k: int| 0 <= k < ds.len() && (#[trigger] ds[k]).is_extern;
                lemma_extern_align_unique(ds, k, ds.len());
                lemma_align_up_props(static_end, ds[k].align_bytes as nat);
            }
            assert(static_end <= declared_total_bytes(l));
        }
    }
    assert forall|i: int, j: int| #![trigger o[i], o[j]] 0 <= i < j < ds.len() implies o[i]
        + region_bytes(l, ds[i]) <= o[j] || o[j] + region_bytes(l, ds[j]) <= o[i] by {
        if ds[i].is_extern {
            assert(!ds[j].is_extern);
            static_prefix_bound(ds, j as nat, ds.len());
            lemma_align_up_props(static_end, ds[i].align_bytes as nat);
            assert(o[j] + region_bytes(l, ds[j]) <= static_end <= o[i]);
        } else if ds[j].is_extern {
            static_prefix_bound(ds, i as nat, ds.len());
            lemma_align_up_props(static_end, ds[j].align_bytes as nat);
            assert(o[i] + region_bytes(l, ds[i]) <= static_end <= o[j]);
        } else {
            static_prefix_bound(ds, i as nat, j as nat);
            lemma_align_up_props(static_declared_bytes(ds, j as nat), ds[j].align_bytes as nat);
            assert(o[i] + region_bytes(l, ds[i]) <= o[j]);
        }
    }
    Placement { origin: 0, offsets: o }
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
