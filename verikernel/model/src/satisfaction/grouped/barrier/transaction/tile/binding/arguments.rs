//! Typed launch ABI: a pointer prefix and one by-value argument per map.
//! The packed offsets witness existence only. All legal argument placements
//! and input images satisfying `bound` remain available to the execution.
use super::*;
use crate::effects::element::{self, ownership as cells};
use crate::launch::CoreParamDecl;

mod controls;
pub mod input;

verus! {

pub open spec fn first_map(n: int) -> int {
    64 * ((8 * n + 63) / 64)
}

pub open spec fn area(n: int, m: int) -> int {
    if m == 0 {
        8 * n
    } else {
        first_map(n) + 128 * m
    }
}

/// Map IDs are dense independently of parameter IDs. The buffer projection
/// need not be injective: two boxes can view the same allocation.
pub open spec fn declarations(s: &OpSpec, l: &CoreLaunch) -> bool {
    let ps = l.params@;
    let ms = l.tensor_maps@;
    let n = s.domain.buffers@.len();
    &&& kernel_symbol(l.entry_name@)
    &&& s.domain.dims@.len() == 0 && s.domain.scalars@.len() == 0
    &&& ps.len() == n + ms.len() && area(n as int, ms.len() as int) <= 32764
    &&& forall|i: int|
        0 <= i < ps.len() ==> {
            let p = #[trigger] ps[i];
            &&& kernel_symbol(p.name@) && p.name@ != l.entry_name@
            &&& p.param_id == i
            &&& p.kind == if i < n {
                CoreParamKind::Ptr { buf_id: i as u32 }
            } else {
                CoreParamKind::TensorMap { map_id: (i - n) as u32 }
            }
        }
    &&& forall|i: int, j: int|
        0 <= i < j < ps.len() ==> (#[trigger] ps[i]).name@ != (#[trigger] ps[j]).name@
    &&& forall|j: int|
        0 <= j < ms.len() ==> {
            let m = #[trigger] ms[j];
            &&& m.map_id == j && m.buf_id < n
        }
}

pub open spec fn pointers(s: &OpSpec, l: &CoreLaunch) -> Seq<CoreParamDecl> {
    l.params@.take(s.domain.buffers@.len() as int)
}

/// Use the caller's actual pointer values and storage widths, even for
/// write-only buffers absent from the initial byte image.
pub open spec fn allocations(s: &OpSpec, inp: &InputState, ctx: ThreadContext) -> Map<
    u32,
    Allocation,
> {
    Map::new(
        ctx.params_u64.dom(),
        |i: u32|
            Allocation {
                base: ctx.params_u64[i],
                bytes: (element::end(s, inp, ctx, i) - ctx.params_u64[i]) as nat,
            },
    )
}

pub open spec fn bound(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    &&& declarations(s, l) && layout(l, b) && ctx.target_arch == l.target_arch
    &&& cells::binding(s, inp, pointers(s, l), ctx, mem)
    &&& b.buffers == allocations(s, inp, ctx)
    &&& forall|j: int|
        0 <= j < l.tensor_maps@.len() ==> {
            let i = (#[trigger] l.tensor_maps@[j]).buf_id;
            &&& ctx.params_u64[i] > 0 && ctx.params_u64[i] % 16 == 0
        }
}

proof fn find(ps: Seq<CoreParamDecl>, id: u32, i: int)
    requires
        0 <= i <= id < ps.len(),
        forall|j: int| 0 <= j < ps.len() ==> (#[trigger] ps[j]).param_id == j,
    ensures
        spec_find_param_rec(ps, id, i) == Some(ps[id as int]),
    decreases id - i,
{
    if i < id {
        find(ps, id, i + 1);
    }
}

spec fn packed(n: int, i: int) -> nat {
    if i < n {
        (8 * i) as nat
    } else {
        (first_map(n) + 128 * (i - n)) as nat
    }
}

proof fn pack(s: &OpSpec, l: &CoreLaunch, buffers: Map<u32, Allocation>) -> (b: Binding)
    requires
        declarations(s, l),
    ensures
        layout(l, b),
        b.buffers == buffers,
{
    let n = s.domain.buffers@.len() as int;
    let ps = l.params@;
    let b = Binding { origin: 64, offsets: Seq::new(ps.len(), |i: int| packed(n, i)), buffers };
    assert(8 * n <= first_map(n) < 8 * n + 64);
    assert(8 * n <= 32764 && ps.len() < 4294967296);

    assert forall|i: int| 0 <= i < ps.len() implies {
        let p = #[trigger] ps[i];
        let w = argument_bytes(p.kind);
        &&& spec_find_param_decl(l, p.param_id) == Some(p)
        &&& b.offsets[i] as int % (if p.kind is TensorMap {
            64int
        } else {
            w
        }) == 0
        &&& b.offsets[i] + w <= 32764
    } by {
        assert(ps[i].param_id == i);
        find(ps, ps[i].param_id, 0);
        if i < n {
        } else {
            assert(l.tensor_maps@.len() > 0);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < ps.len() implies {
        let p = #[trigger] ps[i];
        let r = #[trigger] ps[j];
        &&& p.kind is TensorMap ==> p.kind != r.kind
        &&& b.offsets[i] + argument_bytes(p.kind) <= b.offsets[j]
    } by {
        if i < n {
            if j < n {
            } else {
                assert(first_map(n) <= b.offsets[j]);
            }
        } else {
            assert((i - n) as u32 != (j - n) as u32);
        }
    }
    b
}

pub proof fn lemma_exists(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    coords: ThreadCoords,
    choices: spec_fn(nat) -> int,
) -> (w: (Binding, ThreadContext, Map<int, int>))
    requires
        declarations(s, l),
        input_valid(s, inp),
        forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> element::supported(
                #[trigger] buffer_dtype_at(s, i),
            ),
        forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> {
                let sh = #[trigger] buffer_shape(s, inp, i);
                &&& sh.len() == 1 && 1 <= sh[0] <= 4294967296
            },
    ensures
        bound(s, inp, l, w.0, w.1, w.2),
        w.1.coords == coords && w.1.scalar_choices == choices,
{
    hide(input_valid);
    hide(buffer_shape);
    hide(cells::binding);
    hide(layout);
    let n = s.domain.buffers@.len();
    assert(8 * n <= first_map(n as int));
    assert(8 * n <= 32764);
    assert(cells::pointers(s, pointers(s, l))) by {
        let ps = pointers(s, l);
        assert forall|i: int| 0 <= i < ps.len() implies {
            let p = #[trigger] ps[i];
            &&& p.param_id == i && p.kind == (CoreParamKind::Ptr { buf_id: i as u32 })
        } by {
            assert(ps[i] == l.params@[i]);
        }
    }
    let (ctx, mem) = cells::lemma_binding_exists(
        s,
        inp,
        pointers(s, l),
        l.target_arch,
        coords,
        choices,
    );
    let b = pack(s, l, allocations(s, inp, ctx));
    (b, ctx, mem)
}

proof fn span(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    ctx: ThreadContext,
    mem: Map<int, int>,
    i: u32,
)
    requires
        bound(s, inp, l, b, ctx, mem),
        i < s.domain.buffers@.len(),
    ensures
        b.buffers.dom().contains(i) && b.buffers[i].base == ctx.params_u64[i],
        b.buffers[i].base + b.buffers[i].bytes == element::end(s, inp, ctx, i)
            <= 18446744073709551616,
        buffer_shape(s, inp, i as int).len() == 1,
{
    hide(input_valid);
    hide(layout);
    hide(buffer_shape);
    assert(crate::satisfaction::binding::interval(s, inp, ctx, i));
    assert(buffer_shape(s, inp, i as int)[0] > 0);
    assert(element::end(s, inp, ctx, i) >= ctx.params_u64[i]);
}

/// Resolve both tables and prove the allocation has no competing owner.
pub proof fn lemma_lookup(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    ctx: ThreadContext,
    mem: Map<int, int>,
    id: u32,
)
    requires
        bound(s, inp, l, b, ctx, mem),
        id < l.tensor_maps@.len(),
    ensures
        ({
            let j = s.domain.buffers@.len() + id;
            let m = l.tensor_maps@[id as int];
            let a = b.buffers[m.buf_id];
            &&& descriptor(l, b, id) == Some(
                Descriptor { param_id: j as u32, address: b.origin + b.offsets[j as int], map: m },
            )
            &&& owns(b, m.buf_id, a) && a.base == ctx.params_u64[m.buf_id] > 0 && a.base % 16 == 0
            &&& a.base + a.bytes == element::end(s, inp, ctx, m.buf_id) <= 18446744073709551616
        }),
{
    hide(input_valid);
    hide(layout);
    hide(descriptor);
    hide(buffer_shape);
    hide(element::end);
    let j = s.domain.buffers@.len() + id;
    let m = l.tensor_maps@[id as int];
    assert(l.params@[j as int].param_id == j && m.map_id == id);
    super::lemma_lookup(l, b, id, j as int, id as int);
    let i = m.buf_id;
    span(s, inp, l, b, ctx, mem, i);
    let a = b.buffers[i];
    assert forall|k: u32| k != i && b.buffers.dom().contains(k) implies {
        let other = #[trigger] b.buffers[k];
        a.base + a.bytes <= other.base || other.base + other.bytes <= a.base
    } by {
        assert(ctx.params_u64.dom().contains(k));
        span(s, inp, l, b, ctx, mem, k);
    }
}

} // verus!
