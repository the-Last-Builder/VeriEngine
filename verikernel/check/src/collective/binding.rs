//! Bind the actual rank contexts and initial image to the frozen peer ABI.
use super::abi::*;
use super::bytes::*;
use super::cell::*;
use super::contract::*;
use super::image::*;
use super::layout::*;
use super::numeric::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::effects::element;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::peer::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

impl Scene {
    pub open spec fn contexts(self) -> Seq<ThreadContext> {
        Seq::new(self.n() as nat, |r: int| self.context(r))
    }

    pub open spec fn input(self, r: int) -> InputState {
        InputState {
            dims: |_: u32| 0int,
            scalar_bits: |_: u32| 0int,
            tensors: |b: u32|
                tensor::bit_tensor(
                    seq![8 * self.n()],
                    true,
                    |p: Seq<int>|
                        {
                            let i = p[0];
                            if b == 0 && i % 8 == 0 {
                                (self.values)(r, i / 8)
                            } else if b == 1 && i % 4 == 0 {
                                let k = i / 4;
                                self.initial(Cell::Flag(r, k % self.n(), k / self.n()))
                            } else {
                                0int
                            }
                        },
                ),
        }
    }

    pub open spec fn tables(self, s: &OpSpec, l: &CoreLaunch, h: SysHistory, r: int) -> bool {
        forall|b: u32|
            b < 3 ==> #[trigger] param_table_bound(
                s,
                l,
                &self.input(r),
                self.contexts(),
                self.init(),
                h,
                (3 + b) as u32,
                self.n() as nat,
            )
    }
}

pub proof fn lemma_input(a: Scene, s: &OpSpec, r: int)
    requires
        a.valid(),
        storage(a.plan, s),
        0 <= r < a.n(),
    ensures
        input_valid(s, &a.input(r)),
{
    let inp = a.input(r);
    reveal(vstd::arithmetic::power::pow);
    assert(unit(0)) by (compute);
    assert forall|b: int| #![trigger s.domain.buffers@[b]] 0 <= b < 3 implies buffer_input_ok(
        s,
        &inp,
        b,
    ) by {
        lemma_shape(a.plan, s, &inp, b);
        let decl = &s.domain.buffers@[b];
        let t = (inp.tensors)(b as u32);
        assert(t.dims == buffer_shape(s, &inp, b));
        assert(t.defined);
        assert forall|p: Seq<int>|
            verimath_model::opspec::tensor::inside(t.dims, p) implies input_bits_value_ok(
            decl.dtype,
            #[trigger] (t.at)(p),
            decl.value_range,
        ) by {
            let i = p[0];
            assert(0 <= i < 8 * a.n());
            let w = (t.at)(p);
            if b == 0 {
                assert(Storage::Bf16.finite(w));
                if !(a.plan.family is AllGather) {
                    assert(unit(w));
                }
            } else if b == 1 {
                assert(0 <= w <= u32::MAX);
                assert(vstd::arithmetic::power2::pow2(32) == 4294967296) by (compute);
                assert(Storage::U32.finite(w));
            }
        }
    }
    assert(domain_assumptions(s, &inp));
}

pub open spec fn writes_in_buffers(a: Scene, h: SysHistory) -> bool {
    forall|loc: SysLoc|
        present(h, loc) ==> {
            let e = (#[trigger] access(h, loc)).event;
            e.is_write ==> exists|i: int|
                3 <= i && #[trigger] within(&a.layout, i, e.addr, e.width as int)
        }
}

proof fn lemma_immutable(a: Scene, h: SysHistory, b: int)
    requires
        a.valid(),
        writes_in_buffers(a, h),
        0 <= b < 3,
    ensures
        table_immutable(h, a.layout.addr(b), a.n() as nat),
{
    let l = a.layout;
    assert forall|loc: SysLoc| present(h, loc) implies {
        let e = (#[trigger] access(h, loc)).event;
        e.is_write ==> e.addr + e.width <= l.addr(b) || l.addr(b) + 8 * a.n() <= e.addr
    } by {
        let e = access(h, loc).event;
        if e.is_write {
            let i = choose|i: int| 3 <= i && #[trigger] within(&l, i, e.addr, e.width as int);
            lemma_regions(&l, b, i);
        }
    }
}

proof fn entry(a: Scene, b: u32, k: int)
    requires
        a.valid(),
        b < 3,
        0 <= k < a.n(),
    ensures
        ({
            let l = a.layout;
            let table = l.addr(b as int);
            let base = l.base(b as int, k);
            let width = extent(a.n(), b as int);
            &&& table_word(a.init(), table, k) == base
            &&& a.contexts()[k].params_u64[b] as int == base
            &&& 0 <= base && base % 2 == 0 && base % 4 == 0
            &&& base + width <= 18446744073709551616
            &&& table + 8 * a.n() <= base || base + width <= table
        }),
{
    lemma_image(a, Cell::Table(b as int, k));
    lemma_buffer(&a.layout, b as int, k);
    lemma_regions(&a.layout, b as int, 3 + 3 * k + b);
}

proof fn table_entries(a: Scene, b: u32, bases: Seq<int>)
    requires
        a.valid(),
        b < 3,
        bases.len() == a.n(),
        forall|k: int|
            0 <= k < a.n() ==> #[trigger] bases[k] == a.contexts()[k].params_u64[b] as int,
    ensures
        table_bound(a.init(), a.layout.addr(b as int), bases, extent(a.n(), b as int) as nat, 2),
        table_bound(a.init(), a.layout.addr(b as int), bases, extent(a.n(), b as int) as nat, 4),
{
    let l = a.layout;
    let table = l.addr(b as int);
    let w = extent(a.n(), b as int) as nat;
    assert(0 < table && table % 16 == 0 && table + 8 * a.n() <= 18446744073709551616);
    assert forall|i: int| table <= i < table + 8 * a.n() implies #[trigger] a.init().dom().contains(
        i,
    ) by {
        let k = (i - table) / 8;
        let cell = Cell::Table(b as int, k);
        cell_byte(a, cell, i);
    }
    lemma_bytes(a.init(), table, 8 * a.n() as nat);
    assert forall|k: int| 0 <= k < bases.len() implies {
        &&& table_word(a.init(), table, k) == #[trigger] bases[k]
        &&& 0 <= bases[k] && bases[k] % 2 == 0 && bases[k] % 4 == 0
        &&& bases[k] + w <= 18446744073709551616
        &&& table + 8 * bases.len() <= bases[k] || bases[k] + w <= table
    } by {
        entry(a, b, k);
        assert(bases[k] == l.base(b as int, k));
    }
    assert forall|j: int, k: int| 0 <= j < k < bases.len() implies #[trigger] bases[j] + w
        <= #[trigger] bases[k] || bases[k] + w <= bases[j] by {
        entry(a, b, j);
        entry(a, b, k);
        lemma_buffer(&l, b as int, j);
        lemma_buffer(&l, b as int, k);
        lemma_regions(&l, 3 + 3 * j + b, 3 + 3 * k + b);
        assert(bases[j] == l.base(b as int, j));
        assert(bases[k] == l.base(b as int, k));
    }
}

pub proof fn lemma_tables(a: Scene, s: &OpSpec, l: &CoreLaunch, h: SysHistory, r: int)
    requires
        a.valid(),
        storage(a.plan, s),
        launch_ok(a.plan, s, l, a.layout.target),
        writes_in_buffers(a, h),
        0 <= r < a.n(),
    ensures
        a.tables(s, l, h, r),
{
    reveal(param_table_bound);
    lemma_input(a, s, r);
    assert forall|b: u32| b < 3 implies #[trigger] param_table_bound(
        s,
        l,
        &a.input(r),
        a.contexts(),
        a.init(),
        h,
        (3 + b) as u32,
        a.n() as nat,
    ) by {
        let id = (3 + b) as u32;
        assert(l.params@[id as int].kind == kind(id as int, a.plan.world_size));
        lemma_shape(a.plan, s, &a.input(r), b as int);
        let ty = buffer_dtype_at(s, b as int);
        let bytes = tensor::size(buffer_shape(s, &a.input(r), b as int)) * element::width(ty);
        assert(bytes == extent(a.n(), b as int)) by {
            if b == 1 {
                assert(element::width(ty) == 4);
            } else {
                assert(element::width(ty) == 2);
            }
        }
        let bases = Seq::new(a.n() as nat, |k: int| a.contexts()[k].params_u64[b] as int);
        table_entries(a, b, bases);
        assert(element::width(ty) == 2 || element::width(ty) == 4);
        lemma_immutable(a, h, b as int);
        assert forall|k: int| 0 <= k < a.n() implies {
            let ctx = #[trigger] a.contexts()[k];
            &&& ctx.params_u64.dom().contains(b) && ctx.params_u64.dom().contains(id)
            &&& ctx.params_u64[id] as int == a.layout.addr(b as int)
        } by {}
    }
}

} // verus!
