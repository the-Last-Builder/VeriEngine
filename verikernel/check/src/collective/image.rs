//! Realize a single address space for arbitrary finite input columns, legal
//! table placements and per-pair delivery times. Only tables, inputs and
//! mailbox words need initial bytes. Padding and outputs may be absent.
use super::bytes::*;
use super::cell::*;
use super::layout::*;
use super::numeric::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub type Delay = spec_fn(nat, nat) -> nat;

pub type Values = spec_fn(int, int) -> int;

pub ghost struct Scene {
    pub layout: Layout,
    pub plan: Plan,
    pub prior: u32,
    pub other: u32,
    /// Any other initialized bytes in the common address space.
    pub background: Map<int, u8>,
    pub values: Values,
    pub delay: Delay,
    pub choices: spec_fn(int, nat) -> int,
}

impl Scene {
    pub open spec fn n(self) -> int {
        self.plan.world_size as int
    }

    pub open spec fn valid(self) -> bool {
        &&& self.layout.valid() && self.plan.valid()
        &&& self.layout.world_size == self.plan.world_size
        &&& self.prior != self.plan.epoch.word
        &&& forall|k: int, j: int|
            0 <= k < self.n() && 0 <= j < self.n() ==> {
                let v = #[trigger] (self.values)(k, j);
                &&& Storage::Bf16.finite(v)
                &&& !(self.plan.family is AllGather) ==> unit(v)
            }
        &&& forall|q: nat, c: nat|
            q < self.n() && c < self.n() ==> #[trigger] (self.delay)(q, c) < 4
    }

    pub open spec fn context(self, k: int) -> ThreadContext {
        let l = self.layout;
        ThreadContext {
            coords: single_thread_coords(),
            params_u32: Map::empty(),
            params_u64: Map::new(
                set![0u32,1u32,2u32,3u32,4u32,5u32],
                |b: u32|
                    if b < 3 {
                        l.base(b as int, k) as u64
                    } else {
                        l.addr(b - 3) as u64
                    },
            ),
            target_arch: l.target,
            scalar_choices: |i: nat| (self.choices)(k, i),
        }
    }

    pub open spec fn flag(self, c: int, q: int) -> Cell {
        Cell::Flag(q, c, self.plan.epoch.slot as int)
    }

    pub open spec fn column(self, j: int) -> Column {
        |k: int| (self.values)(k, j)
    }

    #[verifier::opaque]
    pub open spec fn result(self, j: int) -> int {
        let arch = self.layout.target;
        if self.plan.family is AllGather {
            (self.values)(j, j)
        } else {
            narrow(arch, tree(arch, self.column(j), 0, self.n() as nat))
        }
    }

    pub open spec fn initial(self, x: Cell) -> int {
        match x {
            Cell::Table(b, k) => self.layout.base(b, k),
            Cell::Input(k, j) => (self.values)(k, j),
            Cell::Output(..) => 0,
            Cell::Flag(q, c, s) => if q == c {
                0
            } else if self.plan.epoch.slot == s {
                self.prior as int
            } else {
                self.other as int
            },
        }
    }

    pub open spec fn covers(self, x: Cell, i: int) -> bool {
        &&& x.valid(self.n()) && !(x is Output)
        &&& x.addr(&self.layout) <= i < x.addr(&self.layout) + x.width()
    }

    pub open spec fn supplied(self, i: int) -> bool {
        exists|x: Cell| #[trigger] self.covers(x, i)
    }

    #[verifier::opaque]
    pub open spec fn init(self) -> Map<int, int> {
        Map::new(
            vstd::set_lib::set_int_range(0, 18446744073709551616).filter(
                |i: int| self.supplied(i) || self.background.dom().contains(i),
            ),
            |i: int|
                if self.supplied(i) {
                    let x = choose|x: Cell| #[trigger] self.covers(x, i);
                    word_byte(self.initial(x), i - x.addr(&self.layout))
                } else {
                    self.background[i] as int
                },
        )
    }
}

pub proof fn lemma_result(s: Scene, j: int)
    requires
        s.valid(),
        0 <= j < s.n(),
    ensures
        Storage::Bf16.finite(s.result(j)),
        !(s.plan.family is AllGather) ==> verimath_model::opspec::value::abs(
            Storage::Bf16.decode(s.result(j)),
        ) <= 9real,
        0 <= s.result(j) < 65536,
        s.plan.family is AllGather ==> s.result(j) == (s.values)(j, j),
        !(s.plan.family is AllGather) ==> verimath_model::opspec::value::abs(
            Storage::Bf16.decode(s.result(j)) - ideal(s.column(j), 0, s.n() as nat),
        ) <= budget(s.n()),
{
    reveal(Scene::result);
    if s.plan.family is AllGather {
        crate::model_proofs::hardware_packed::layout((s.values)(j, j));
    } else {
        assert(bounded(s.column(j), 0, s.n() as nat));
        lemma_reduction(s.layout.target, s.column(j), s.n() as nat);
    }
}

pub proof fn lemma_init(s: Scene)
    ensures
        spec_mem_well_formed(s.init()),
{
    reveal(Scene::init);
    vstd::set_lib::lemma_int_range(0, 18446744073709551616);
    assert forall|i: int| #[trigger] s.init().dom().contains(i) implies 0 <= i
        < 18446744073709551616 && 0 <= s.init()[i] < 256 by {
        if !s.supplied(i) {
            assert(s.background.dom().contains(i));
        }
    }
}

pub proof fn cell_byte(s: Scene, x: Cell, i: int)
    requires
        s.valid(),
        x.valid(s.n()),
        !(x is Output),
        x.addr(&s.layout) <= i < x.addr(&s.layout) + x.width(),
    ensures
        s.init().dom().contains(i),
        s.init()[i] == word_byte(s.initial(x), i - x.addr(&s.layout)),
{
    reveal(Scene::init);
    vstd::set_lib::lemma_int_range(0, 18446744073709551616);
    lemma_cell(&s.layout, x);
    assert(s.covers(x, i));
    assert(s.supplied(i));
    let y = choose|y: Cell| #[trigger] s.covers(y, i);
    lemma_cell(&s.layout, y);
    lemma_distinct(&s.layout, x, y);
}

pub proof fn lemma_image(s: Scene, x: Cell)
    requires
        s.valid(),
        x.valid(s.n()),
        !(x is Output),
    ensures
        ({
            let a = x.addr(&s.layout);
            let w = s.initial(x);
            &&& spec_first_uninit_byte(s.init(), a, x.width()) == None
            &&& spec_bytes_initialized(s.init(), a, x.width())
            &&& x is Table ==> word::spec_load_u64_le(s.init(), a) == w
            &&& x is Input ==> spec_load_u16_le(s.init(), a) == w
            &&& x is Flag ==> spec_load_u32_le(s.init(), a) == w
            &&& x is Flag ==> spec_mem_bytes_le(s.init(), a) == spec_u32_le_bytes(w)
        }),
{
    lemma_cell(&s.layout, x);
    lemma_init(s);
    let a = x.addr(&s.layout);
    assert forall|i: int| a <= i < a + x.width() implies #[trigger] s.init().dom().contains(i) by {
        cell_byte(s, x, i);
    }
    assert forall|i: int| a <= i < a + x.width() implies #[trigger] s.init()[i] == word_byte(
        s.initial(x),
        i - a,
    ) by {
        cell_byte(s, x, i);
    }
    lemma_bytes(s.init(), a, x.width());
    let w = s.initial(x);
    if let Cell::Input(k, j) = x {
        crate::model_proofs::hardware_packed::layout((s.values)(k, j));
        assert(s.init()[a] == w % 256 && s.init()[a + 1] == (w / 256) % 256);
        assert(w == w % 256 + 256 * (w / 256));
    } else {
        assert(0 <= w < 18446744073709551616);
        lemma_low_word(s.init(), a, w, 0);
        if x is Table {
            lemma_low_word(s.init(), a, w, 4);
            assert(w == w % 4294967296 + 4294967296 * (w / 4294967296));
        }
    }
}

} // verus!
