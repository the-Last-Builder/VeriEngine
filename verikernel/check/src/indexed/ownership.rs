//! A cell has one writer. Its owner may also read the cell before writing it.
//! Read-only cells are shared. Every transfer covers exactly one full cell.
use super::*;

verus! {

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Grid {
    pub s: OpSpec,
    pub p: KernelProgram,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub choices: spec_fn(nat, nat) -> int,
    pub owner: spec_fn(Shape) -> int,
    pub keep: spec_fn(Shape) -> bool,
}

pub open spec fn single_output(s: &OpSpec) -> bool {
    let out = s.math.outputs@[0].target;
    &&& s.math.outputs@.len() == 1
    &&& out < s.domain.buffers@.len()
    &&& element::supported(buffer_dtype_at(s, out as int))
    &&& acc_dtype_ok(Storage::F32, s.numerics.min_acc_dtype)
    &&& access_at(s, out as int) == Some(Access::Out) || access_at(s, out as int) == Some(
        Access::InOut,
    )
    &&& null_slot_protected_at(s, out as int) ==> access_at(s, out as int) == Some(Access::InOut)
    &&& forall|b: int|
        0 <= b < s.domain.buffers@.len() && b != out ==> #[trigger] access_at(s, b) == Some(
            Access::In,
        )
}

/// The value at a store must independently meet the mathematical reference
/// and the error policy on the actual, rounded code.
pub open spec fn correct(s: &OpSpec, inp: &InputState, p: Shape, w: int, z: Option<Cut>) -> bool {
    let o = s.math.outputs@[0];
    let d = buffer_dtype_at(s, o.target as int);
    let v = eval_expr(s, inp, p, Seq::empty(), &o.body);
    &&& reference_value_defined(d, v)
    &&& quantity::agrees(v, ideal_scalar(d, w, z))
    &&& d.finite(w)
    &&& s.numerics.require_finite ==> reference_finite_storable(d, v)
    &&& match resolved_policy(s, o.target as int) {
        Some(policy) => policy is Bounded && value_within(&policy, d.decode(w), v),
        None => false,
    }
}

impl Grid {
    pub open spec fn contexts(self) -> Seq<ThreadContext> {
        g::grid_contexts(&self.l, &self.inp, self.base, self.choices)
    }

    pub open spec fn c(self) -> ThreadContext {
        self.contexts()[0]
    }

    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        kernel_lines(&self.p)
    }

    pub open spec fn init(self) -> ThreadState {
        spec_initial_state_for_program(&self.p, self.mem)
    }

    pub open spec fn out(self) -> u32 {
        self.s.math.outputs@[0].target
    }

    pub open spec fn dtype(self) -> Storage {
        buffer_dtype_at(&self.s, self.out() as int)
    }

    pub open spec fn pos(self, p: Shape) -> Location {
        Location { b: self.out(), p }
    }

    pub open spec fn valid(self, x: Location) -> bool {
        g::cell(&self.s, &self.inp, x.b, x.p)
    }

    pub open spec fn addr(self, x: Location) -> int {
        x.at(&self.s, &self.inp, self.c())
    }

    pub open spec fn writable(self, x: Location) -> bool {
        self.valid(x) && !protected_location(&self.s, x.b as int, x.p)
    }

    pub open spec fn output(self, p: Shape) -> bool {
        self.writable(self.pos(p))
    }

    pub open spec fn old(self, x: Location) -> int {
        old_bits(&self.inp, x.b as int, x.p)
    }

    pub open spec fn bound(self) -> bool {
        &&& self.contexts().len() > 0
        &&& g::binding(&self.s, &self.l, &self.inp, self.base, self.mem)
        &&& input_valid(&self.s, &self.inp)
        &&& single_output(&self.s)
        &&& binding::fits(&self.s, &self.inp)
        &&& binding::layout(&self.s, &self.l, &self.inp, self.c())
    }

    pub open spec fn assigned(self) -> bool {
        &&& self.bound()
        &&& forall|p: Shape| #[trigger]
            self.output(p) ==> 0 <= (self.owner)(p) < self.contexts().len()
        &&& forall|p: Shape| #[trigger]
            self.valid(self.pos(p)) && !self.output(p) ==> correct(
                &self.s,
                &self.inp,
                p,
                self.old(self.pos(p)),
                None,
            )
    }

    pub open spec fn permit(self, t: int, e: MemoryEvent, x: Location) -> bool {
        &&& g::permitted_at(&self.s, &self.inp, self.c(), e, x.b, x.p)
        &&& e.is_write ==> x.b == self.out()
        &&& x.b == self.out() ==> (self.owner)(x.p) == t
    }

    pub open spec fn allowed(self, t: int, e: MemoryEvent) -> bool {
        exists|x: Location| self.permit(t, e, x)
    }

    pub open spec fn copies(self, e: MemoryEvent) -> bool {
        forall|i: int|
            0 <= i < e.width ==> self.mem.dom().contains(e.addr + i) && #[trigger] e.bytes[i]
                == self.mem[e.addr + i]
    }

    pub open spec fn payload(self, p: Shape, e: MemoryEvent, w: int, z: Option<Cut>) -> bool {
        let x = self.pos(p);
        &&& e.is_write
        &&& g::event_at(&self.s, &self.inp, self.c(), e, x.b, x.p)
        &&& e.bytes == element::bytes(self.dtype(), w)
        &&& correct(&self.s, &self.inp, p, w, z)
        &&& (self.keep)(p) ==> self.copies(e)
    }

    pub open spec fn stored(self, p: Shape, ev: Seq<MemoryEvent>, v: IdealValues) -> bool {
        exists|i: int, w: int|
            0 <= i < ev.len() && self.payload(p, ev[i], w, v.words.get(self.addr(self.pos(p))))
    }

    pub open spec fn lane(self, t: int, ev: Seq<MemoryEvent>, v: IdealValues) -> bool {
        &&& forall|i: int| 0 <= i < ev.len() ==> self.allowed(t, #[trigger] ev[i])
        &&& forall|i: int, j: int|
            0 <= i < j < ev.len() && #[trigger] ev[i].is_write && #[trigger] ev[j].is_write
                ==> ev[i].addr != ev[j].addr
        &&& forall|p: Shape| #[trigger]
            self.output(p) && (self.owner)(p) == t ==> self.stored(p, ev, v)
        &&& forall|a: int| #[trigger]
            v.words.dom().contains(a) ==> exists|i: int|
                0 <= i < ev.len() && #[trigger] ev[i].is_write && ev[i].addr == a
    }
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Traces {
    pub ev: Seq<Seq<MemoryEvent>>,
    pub values: Seq<IdealValues>,
}

impl Traces {
    pub open spec fn valid(self, h: Grid) -> bool {
        &&& h.assigned()
        &&& self.ev.len() == self.values.len() == h.contexts().len()
        &&& forall|t: int|
            0 <= t < self.ev.len() ==> #[trigger] h.lane(t, self.ev[t], self.values[t])
    }

    pub open spec fn supplied(self, words: Map<int, Cut>) -> bool {
        forall|a: int, z: Cut| #[trigger]
            words.contains_pair(a, z) <==> exists|t: int|
                0 <= t < self.values.len() && (#[trigger] self.values[t]).words.contains_pair(a, z)
    }
}

pub proof fn input(h: Grid, x: Location)
    requires
        h.bound(),
        h.valid(x),
        readable_buffer(&h.s, x.b as int),
    ensures
        spec_bytes_initialized(h.mem, h.addr(x), x.width(&h.s)),
        element::load(buffer_dtype_at(&h.s, x.b as int), h.mem, h.addr(x)) == h.old(x),
        buffer_dtype_at(&h.s, x.b as int).finite(h.old(x)),
{
    hide(well_formed);
    reveal(g::binding);
    assert(g::cell(&h.s, &h.inp, x.b, x.p));
    assert(h.c().params_u64 == h.base.params_u64);
    assert(buffer_input_ok(&h.s, &h.inp, x.b as int));
    assert(h.old(x) == ((h.inp.tensors)(x.b).at)(x.p));
}

pub proof fn separation(h: Grid, x: Location, y: Location)
    requires
        h.bound(),
        h.valid(x),
        h.valid(y),
        h.addr(x) < h.addr(y) + y.width(&h.s),
        h.addr(y) < h.addr(x) + x.width(&h.s),
    ensures
        x == y,
{
    binding::disjoint(&h.s, &h.l, &h.inp, h.c(), x, y);
}

pub proof fn permit(h: Grid, t: int, e: MemoryEvent) -> (x: Location)
    requires
        h.allowed(t, e),
    ensures
        h.permit(t, e, x),
        h.valid(x),
        h.addr(x) == e.addr,
        x.width(&h.s) == e.width,
{
    choose|x: Location| h.permit(t, e, x)
}

} // verus!
