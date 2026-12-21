//! A thread may return without a store. Every writable cell, including
//! boundary cells, has exactly one designated thread and one store there.
pub use crate::tiled::ctx::{OnlineExecCtx as Context, OnlineTraceAt as Trace, *};
pub use verikernel_model::effects::{self, element};
pub use verikernel_model::global_effects::*;
pub use verikernel_model::ideal::{grid::*, *};
pub use verikernel_model::interference::*;
pub use verikernel_model::ir::*;
pub use verikernel_model::launch::{CoreLaunch, CoreParamKind, DimExpr};
pub use verikernel_model::machine::*;
pub use verikernel_model::operational::*;
pub use verikernel_model::satisfaction::general as gen_grid;
pub use verimath_model::analysis::Cut;
pub use verimath_model::opspec::expr::*;
pub use verimath_model::opspec::semantics::*;
pub use verimath_model::opspec::tensor::*;
pub use verimath_model::opspec::value::{quantity, *};
pub use verimath_model::opspec::{Access, OpSpec, Storage, TolerancePolicy};
pub use vstd::prelude::*;

verus! {

pub ghost struct Grid {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub p: KernelProgram,
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub choices: spec_fn(nat, nat) -> int,
    pub owner: spec_fn(u32, Shape) -> int,
}

pub ghost struct Cell {
    pub b: u32,
    pub pos: Shape,
}

impl Grid {
    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        verikernel_model::satisfaction::kernel_lines(&self.p)
    }

    pub open spec fn ctxs(self) -> Seq<ThreadContext> {
        gen_grid::grid_contexts(&self.l, &self.inp, self.base, self.choices)
    }

    pub open spec fn init(self) -> ThreadState {
        spec_initial_state_for_program(&self.p, self.mem)
    }

    pub open spec fn lane(self, t: int) -> Context {
        Context { lines: self.lines(), ctx: self.ctxs()[t], init: self.init() }
    }

    pub open spec fn traces(self, ns: Seq<nat>) -> Seq<Seq<MemoryEvent>> {
        isolated_traces(self.lines(), self.ctxs(), self.init(), ns)
    }

    pub open spec fn obs(self, ns: Seq<nat>, after: Map<int, int>) -> Execution {
        gen_grid::observation(
            &self.s,
            &self.inp,
            self.ctxs()[0],
            after,
            self.traces(ns),
            Storage::F32,
        )
    }

    pub open spec fn cell(self, x: Cell) -> bool {
        gen_grid::cell(&self.s, &self.inp, x.b, x.pos)
    }

    pub open spec fn addr(self, x: Cell) -> int {
        gen_grid::cell_address(&self.s, &self.inp, self.base, x.b, x.pos)
    }

    pub open spec fn dtype(self, x: Cell) -> Storage {
        buffer_dtype_at(&self.s, x.b as int)
    }

    pub open spec fn input(self, x: Cell) -> bool {
        self.cell(x) && access_at(&self.s, x.b as int) == Some(Access::In)
    }

    pub open spec fn output(self, x: Cell) -> bool {
        self.cell(x) && access_at(&self.s, x.b as int) == Some(Access::Out)
    }

    pub open spec fn writes(self, t: int, x: Cell) -> bool {
        self.output(x) && (self.owner)(x.b, x.pos) == t
    }

    pub open spec fn at(self, e: MemoryEvent, x: Cell) -> bool {
        gen_grid::event_at(&self.s, &self.inp, self.base, e, x.b, x.pos)
    }

    pub open spec fn reads(self, ev: Seq<MemoryEvent>) -> bool {
        forall|i: int|
            0 <= i < ev.len() ==> !(#[trigger] ev[i]).is_write && exists|x: Cell|
                self.input(x) && self.at(ev[i], x)
    }

    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& gen_grid::binding(&self.s, &self.l, &self.inp, self.base, self.mem)
        &&& self.ctxs().len() > 0
        &&& self.s.numerics.min_acc_dtype == Storage::F32
        &&& forall|b: int|
            0 <= b < self.s.domain.buffers@.len() ==> {
                &&& access_at(&self.s, b) == Some(Access::In) || (access_at(&self.s, b) == Some(
                    Access::Out,
                ) && !null_slot_protected_at(&self.s, b) && buffer_dtype_at(&self.s, b)
                    == Storage::F32)
                &&& element::transferable(#[trigger] buffer_dtype_at(&self.s, b))
            }
        &&& forall|i: int|
            0 <= i < self.s.math.outputs@.len() ==> {
                let b = (#[trigger] self.s.math.outputs@[i]).target;
                b < self.s.domain.buffers@.len() && access_at(&self.s, b as int) == Some(
                    Access::Out,
                )
            }
        &&& forall|x: Cell| #[trigger]
            self.output(x) ==> 0 <= (self.owner)(x.b, x.pos) < self.ctxs().len()
    }

    /// A bounded numerical policy and ideal data flow are separate obligations.
    pub open spec fn value(self, x: Cell, bits: int, provenance: Option<Cut>) -> bool {
        &&& Storage::F32.finite(bits)
        &&& forall|i: int|
            0 <= i < self.s.math.outputs@.len() && (#[trigger] self.s.math.outputs@[i]).target
                == x.b ==> {
                let v = eval_expr(&self.s, &self.inp, x.pos, seq![], &self.s.math.outputs@[i].body);
                let policy = resolved_policy(&self.s, x.b as int);
                &&& reference_value_defined(Storage::F32, v)
                &&& !self.s.numerics.require_finite || reference_finite_storable(Storage::F32, v)
                &&& quantity::agrees(v, ideal_f32(bits, provenance))
                &&& policy is Some && policy->Some_0 is Bounded
                &&& value_within(&policy->Some_0, Storage::F32.decode(bits), v)
            }
    }

    #[verifier::opaque]
    pub open spec fn finished(self, t: int, z: Trace) -> bool {
        let ec = self.lane(t);
        &&& ec.trace_at(z)
        &&& z.st.pc < ec.lines.len() && ec.lines[z.st.pc as int] is Ret
        &&& self.summary(t, z.ev, z.st.mem, z.iv)
    }

    pub open spec fn permitted(self, t: int, e: MemoryEvent) -> bool {
        exists|x: Cell|
            self.at(e, x) && if e.is_write {
                self.writes(t, x)
            } else {
                self.input(x)
            }
    }

    pub open spec fn delivered(
        self,
        x: Cell,
        ev: Seq<MemoryEvent>,
        mem: Map<int, int>,
        iv: IdealValues,
    ) -> bool {
        let a = self.addr(x);
        &&& exists|i: int| 0 <= i < ev.len() && (#[trigger] ev[i]).is_write && self.at(ev[i], x)
        &&& self.value(x, spec_load_u32_le(mem, a), iv.words.get(a))
    }

    #[verifier::opaque]
    pub open spec fn summary(
        self,
        t: int,
        ev: Seq<MemoryEvent>,
        mem: Map<int, int>,
        iv: IdealValues,
    ) -> bool {
        &&& forall|i: int| 0 <= i < ev.len() ==> self.permitted(t, #[trigger] ev[i])
        &&& forall|i: int, j: int|
            0 <= i < j < ev.len() && (#[trigger] ev[i]).is_write && (#[trigger] ev[j]).is_write
                ==> ev[i].addr != ev[j].addr
        &&& forall|x: Cell| #[trigger] self.writes(t, x) ==> self.delivered(x, ev, mem, iv)
    }

    pub open spec fn complete(self, rs: Seq<Trace>) -> bool {
        rs.len() == self.ctxs().len() && forall|t: int|
            0 <= t < rs.len() ==> self.finished(t, #[trigger] rs[t])
    }
}

pub open spec fn lengths(rs: Seq<Trace>) -> Seq<nat> {
    Seq::new(rs.len(), |t: int| rs[t].k)
}

pub open spec fn events(rs: Seq<Trace>) -> Seq<Seq<MemoryEvent>> {
    Seq::new(rs.len(), |t: int| rs[t].ev)
}

} // verus!
