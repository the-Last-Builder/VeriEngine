//! Verified proof lemmas for `launch_placement` declarative specifications.
pub mod placement {
    use verikernel_model::encoding::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement::*;
    use verikernel_model::launch::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::SharedRange;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::*;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn lemma_align_up_props(n: nat, align: nat)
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

pub(crate) proof fn static_prefix_bound(ds: Seq<CoreSharedDecl>, i: nat, n: nat)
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

pub(crate) proof fn lemma_extern_align_unique(ds: Seq<CoreSharedDecl>, k: int, n: nat)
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

pub(crate) proof fn prefix_bound(bytes: Seq<nat>, i: nat, n: nat)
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

pub(crate) proof fn lookup(l: &CoreLaunch, i: int, k: int)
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
}

pub mod descriptor {
    use crate::model_proofs::launch_placement::placement::*;
    use crate::model_proofs::warp_descriptor::descriptor::*;
    use verikernel_model::encoding::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement::descriptor::*;
    use verikernel_model::launch::placement::*;
    use verikernel_model::launch::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::descriptor::*;
    use verikernel_model::warp::matrix::SharedRange;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::*;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn in_window(l: &CoreLaunch, p: Placement, d: Descriptor, s: Start)
    requires
        matches_start(l, p, d, s),
    ensures
        p.origin <= s.byte < p.origin + 262144,
{
    let i = lemma_bound_region(l, p, s.id, s.range);
    lemma_binding(l, p, i);
    match l.target_arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

/// The CTA fits in less than one descriptor period, even when its absolute
/// origin is high and two neighboring addresses straddle a period boundary.
pub proof fn lemma_start_unique(l: &CoreLaunch, p: Placement, d: Descriptor, s: Start, t: Start)
    requires
        matches_start(l, p, d, s),
        matches_start(l, p, d, t),
    ensures
        s == t,
{
    in_window(l, p, d, s);
    in_window(l, p, d, t);
    assert(s.byte == t.byte);
    crate::model_proofs::launch_placement::matrix::lemma_unique(
        l,
        p,
        s.id,
        t.id,
        s.range,
        t.range,
        s.byte,
    );
}

pub(crate) proof fn lemma_relocate(r: SharedRange, relative: int, d: Descriptor)
    requires
        r.base % 16 == 0,
        decode(relative) == Some(d),
    ensures
        ({
            let x = Descriptor { start: ((r.base + d.start) % 262144) as u32, ..d };
            &&& decode(placed_word(r.base, relative)) == Some(x)
            &&& x.start == (r.base + d.start) % 262144
        }),
{
    lemma_decode(relative, d);
    let x = Descriptor { start: ((r.base + d.start) % 262144) as u32, ..d };
    assert(legal(x));
    assert(d.start == 16 * (relative % 16384));
    assert(encode(x) == placed_word(r.base, relative));
    lemma_encode(x);
}

/// Each accepted relative row resolves to its actual binding plus that offset,
/// even when declarations are reordered or padding changes.
pub proof fn lemma_resolve(
    l: &CoreLaunch,
    p: Placement,
    id: u32,
    r: SharedRange,
    relative: int,
    rows: int,
    line: int,
    k: int,
    off: int,
)
    requires
        binding(l, p, id) == Some(r),
        row(relative, SharedRange { base: 0, bytes: r.bytes }, rows, line, k) == Some(off),
    ensures
        resolve(l, p, placed_word(r.base, relative), rows, line, k) == Some(r.base + off),
        (r.base + off) % 16 == 0,
        r.base <= r.base + off && r.base + off + 16 <= r.base + r.bytes <= 4294967296,
{
    lemma_bound_region(l, p, id, r);
    lemma_row(relative, SharedRange { base: 0, bytes: r.bytes }, rows, line, k, off);
    let d = decode(relative)->Some_0;
    lemma_relocate(r, relative, d);
    let actual = decode(placed_word(r.base, relative))->Some_0;
    let s = Start { id, range: r, byte: r.base + d.start };
    assert(matches_start(l, p, actual, s));
    let t = choose|t: Start| matches_start(l, p, actual, t);
    lemma_start_unique(l, p, actual, s, t);
    assert(row_address(actual, line, k) - actual.start == off - d.start);
}

} // verus!
}

pub mod matrix {
    use crate::model_proofs::launch_placement::placement::*;
    use verikernel_model::encoding::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement::matrix::*;
    use verikernel_model::launch::placement::*;
    use verikernel_model::launch::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::matrix::values::*;
    use verikernel_model::warp::matrix::SharedRange;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::*;
    use vstd::prelude::*;

    verus! {

/// Even one common byte determines the declaration, regardless of symbol order.
pub proof fn lemma_unique(
    l: &CoreLaunch,
    p: Placement,
    a: u32,
    b: u32,
    x: SharedRange,
    y: SharedRange,
    byte: int,
)
    requires
        binding(l, p, a) == Some(x),
        binding(l, p, b) == Some(y),
        x.base <= byte < x.base + x.bytes,
        y.base <= byte < y.base + y.bytes,
    ensures
        a == b,
        x == y,
{
    if a != b {
        lemma_disjoint(l, p, a, b, x, y);
    }
}

pub proof fn lemma_resolve(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    r: SharedRange,
) -> (i: int)
    requires
        resolve(l, p, pre, addr) == Some(r),
    ensures
        full(pre),
        valid_rows(r, pre, addr),
        admissible(l, p),
        0 <= i < l.shared_regions@.len(),
        binding(l, p, l.shared_regions@[i].region_id) == Some(r),
        spec_find_shared_decl(l, l.shared_regions@[i].region_id) == Some(l.shared_regions@[i]),
        r.base == p.origin + p.offsets[i] && r.bytes == l.shared_regions@[i].count,
{
    let id = choose|id: u32| covers(l, p, pre, addr, id);
    lemma_bound_region(l, p, id, r)
}

/// Any covering binding is the one returned: the two candidate ranges must
/// contain the same first byte from lane zero's actual source register.
pub proof fn lemma_resolves(
    l: &CoreLaunch,
    p: Placement,
    pre: WarpState,
    addr: Reg32,
    id: u32,
    r: SharedRange,
)
    requires
        full(pre),
        binding(l, p, id) == Some(r),
        valid_rows(r, pre, addr),
    ensures
        resolve(l, p, pre, addr) == Some(r),
{
    assert(covers(l, p, pre, addr, id));
    let other = choose|b: u32| covers(l, p, pre, addr, b);
    let s = binding(l, p, other)->Some_0;
    assert(valid_rows(s, pre, addr));
    assert(r.base <= rows(pre, addr)[0] && s.base <= rows(pre, addr)[0]);
    lemma_unique(l, p, id, other, r, s, rows(pre, addr)[0]);
}

/// Recover the original joint transition, including the exact physical image,
/// footprints and register updates, without choosing a second execution.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    out: ValueTransfer,
) -> (result: (int, Reg32, SharedRange))
    requires
        step(l, p, lines, contexts, pre, shared, v) == Some(out),
    ensures
        admissible(l, p),
        participants(contexts) && contexts[0].target_arch == l.target_arch,
        full(pre) && warp_ready(lines, pre.threads),
        ({
            let (i, addr, r) = result;
            &&& address(lines[pre.threads[0].pc as int]) == Some(addr)
            &&& resolve(l, p, pre, addr) == Some(r) && valid_rows(r, pre, addr)
            &&& 0 <= i < l.shared_regions@.len()
            &&& binding(l, p, l.shared_regions@[i].region_id) == Some(r)
            &&& spec_find_shared_decl(l, l.shared_regions@[i].region_id) == Some(
                l.shared_regions@[i],
            )
            &&& r.base == p.origin + p.offsets[i] && r.bytes == l.shared_regions@[i].count
            &&& matrix_value_step(lines, contexts, r, pre, shared, v) == Some(out)
            &&& matrix_step(lines, contexts, r, pre, shared) == Some(out.physical)
        }),
{
    let addr = address(lines[pre.threads[0].pc as int])->Some_0;
    let r = resolve(l, p, pre, addr)->Some_0;
    let i = lemma_resolve(l, p, pre, addr, r);
    (i, addr, r)
}

pub proof fn lemma_dispatch(
    l: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    id: u32,
    r: SharedRange,
    out: ValueTransfer,
)
    requires
        binding(l, p, id) == Some(r),
        matrix_value_step(lines, contexts, r, pre, shared, v) == Some(out),
        contexts[0].target_arch == l.target_arch,
    ensures
        step(l, p, lines, contexts, pre, shared, v) == Some(out),
{
    let line = lines[pre.threads[0].pc as int];
    assert(address(line) is Some);
    let addr = address(line)->Some_0;
    assert(valid_rows(r, pre, addr));
    lemma_resolves(l, p, pre, addr, id, r);
}

} // verus!
}
