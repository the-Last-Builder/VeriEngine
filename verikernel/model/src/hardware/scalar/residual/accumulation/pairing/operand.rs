//! A direct BF16 load on one thread trace. The schedule selects the dynamic
//! load supplying each row; it need not be injective or in issue order. This
//! does not establish register liveness to a later FMA or execution of the
//! arithmetic rows. The arithmetic, mask and weight premises remain separate.
use super::*;
use crate::effects::{
    self,
    element::{self, ownership},
};
use crate::ir::*;
use crate::launch::CoreParamDecl;
use crate::operational::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;

mod controls;
pub mod live;
pub mod product;

verus! {

/// Match a fetched scale by its physical immediate. Mathematical provenance
/// belongs to ideal transfer and is never inferred here from matching bits.
pub open spec fn scales(line: FlatPtxLine, dst: RegF32, src: RegF32, bits: u32) -> bool {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } } => {
            &&& dst_f == dst && lhs_f == src
            &&& match rhs_f32 {
                F32Operand::Bits { bits: b } | F32Operand::Rounded { bits: b, .. } => b == bits,
                F32Operand::Reg { .. } => false,
            }
        },
        _ => false,
    }
}

pub ghost struct Cell {
    pub buf: u32,
    pub index: int,
}

pub open spec fn direct(e: weighted::Environment, frame: Seq<Value>, id: ValueId) -> Option<Cell> {
    match expr::node_at(e.nodes, id) {
        Some(Expr::Read { buf, index }) => match e.at(frame, index) {
            Value::Int(i) => Some(Cell { buf, index: i }),
            _ => None,
        },
        _ => None,
    }
}

/// Resolve the mathematical source before looking at memory. An application
/// changes the coordinates for the producer's index, not its lexical frame.
pub open spec fn source(e: weighted::Environment, frame: Seq<Value>, id: ValueId) -> Option<Cell> {
    match expr::node_at(e.nodes, id) {
        Some(Expr::At { value, extent, index }) => match e.at(frame, index) {
            Value::Int(i) if 0 <= i < extent => direct(
                weighted::Environment { coords: seq![i], ..e },
                frame,
                value,
            ),
            _ => None,
        },
        _ => direct(e, frame, id),
    }
}

pub ghost struct Run {
    pub params: Seq<CoreParamDecl>,
    pub lines: Seq<FlatPtxLine>,
    pub ctx: ThreadContext,
    pub init: ThreadState,
}

impl Run {
    pub open spec fn bound(self, e: weighted::Environment) -> bool {
        &&& e.nodes == e.op.math.nodes@
        &&& ownership::binding(&e.op, &e.input, self.params, self.ctx, self.init.mem)
    }

    pub open spec fn before(self, k: nat) -> ThreadState {
        spec_trace_state_after(self.lines, self.ctx, self.init, k)
    }

    pub open spec fn event(self, k: nat) -> Option<MemoryEvent> {
        spec_step_mem_event(self.lines, self.ctx, self.before(k), k)
    }

    /// The committed event (not a claimed buffer ID) determines the address.
    /// Only the two bytes of this read must agree with the original image.
    pub open spec fn fetched(self, e: weighted::Environment, k: nat, word: int, c: Cell) -> bool {
        let s = self.before(k);
        &&& s.pc < self.lines.len()
        &&& match self.lines[s.pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalBf16ToF32 { dst_f, .. },
            } => spec_current_f(spec_next_state(self.lines, self.ctx, s), dst_f) == Ok(word),
            _ => false,
        }
        &&& expr::buffer_dtype_at(&e.op, c.buf as int) == Storage::Bf16
        &&& expr::readable_buffer(&e.op, c.buf as int)
        &&& self.event(k) matches Some(ev) && {
            &&& ownership::event_at(&e.op, &e.input, self.ctx, ev, c.buf, seq![c.index])
            &&& effects::byte_unchanged(self.init.mem, s.mem, ev.addr)
            &&& effects::byte_unchanged(self.init.mem, s.mem, ev.addr + 1)
        }
    }

    pub open spec fn supplies(
        self,
        e: weighted::Environment,
        id: ValueId,
        frame: Seq<Value>,
        k: nat,
        word: int,
    ) -> bool {
        source(e, frame, id) matches Some(c) && self.fetched(e, k, word, c)
    }
}

proof fn lemma_direct(e: weighted::Environment, frame: Seq<Value>, id: ValueId, c: Cell)
    requires
        input_valid(&e.op, &e.input),
        direct(e, frame, id) == Some(c),
        expr::buffer_dtype_at(&e.op, c.buf as int) == Storage::Bf16,
        expr::readable_buffer(&e.op, c.buf as int),
        effects::f32_cell(&e.op, &e.input, c.buf, seq![c.index]),
    ensures
        ({
            let h = old_bits(&e.input, c.buf as int, seq![c.index]);
            &&& Storage::Bf16.finite(h)
            &&& e.at(frame, id) == Value::Real(exact(Storage::Bf16.decode(h)))
        }),
{
    hide(verimath_model::opspec::semantics::well_formed);
    hide(verimath_model::opspec::semantics::constraints_hold);
    hide(Quantity::value);
    hide(Cut::native);
    let b = c.buf as int;
    let i = c.index;
    let sh = buffer_shape(&e.op, &e.input, b);
    assert(buffer_input_ok(&e.op, &e.input, b));
    assert(0 <= seq![i][0] < sh[0]);
    assert(old_bits(&e.input, b, seq![i]) == ((e.input.tensors)(c.buf).at)(seq![i]));
    assert(Storage::Bf16.finite(old_bits(&e.input, b, seq![i])));
    reveal_with_fuel(size, 2);
    assert(size(sh.skip(1)) == 1);
    vstd::arithmetic::mul::lemma_mul_basics(sh[0]);
    assert(size(sh) == sh[0]);
    vstd::arithmetic::div_mod::lemma_small_mod(i as nat, sh[0] as nat);
    assert(coord(sh, i)[0] == i);
    assert(coord(sh, i) =~= seq![i]);
}

proof fn lemma_read(e: weighted::Environment, frame: Seq<Value>, id: ValueId, c: Cell)
    requires
        input_valid(&e.op, &e.input),
        source(e, frame, id) == Some(c),
        expr::buffer_dtype_at(&e.op, c.buf as int) == Storage::Bf16,
        expr::readable_buffer(&e.op, c.buf as int),
        effects::f32_cell(&e.op, &e.input, c.buf, seq![c.index]),
    ensures
        ({
            let h = old_bits(&e.input, c.buf as int, seq![c.index]);
            &&& Storage::Bf16.finite(h)
            &&& e.at(frame, id) == Value::Real(exact(Storage::Bf16.decode(h)))
        }),
{
    hide(input_valid);
    if let Some(Expr::At { value, extent, index }) = expr::node_at(e.nodes, id) {
        if let Value::Int(i) = e.at(frame, index) {
            let producer = weighted::Environment { coords: seq![i], ..e };
            lemma_direct(producer, frame, value, c);
            assert(e.at(frame, id) == producer.at(frame, value));
        }
    } else {
        lemma_direct(e, frame, id, c);
    }
}

proof fn lemma_fetched(r: Run, e: weighted::Environment, k: nat, word: int, c: Cell)
    requires
        r.bound(e),
        r.fetched(e, k, word, c),
    ensures
        spec_is_next(r.lines, r.ctx, r.before(k)),
        word == old_bits(&e.input, c.buf as int, seq![c.index]) * 65536,
{
    hide(input_valid);
    let s = r.before(k);
    let a = element::at(&e.op, r.ctx, c.buf, seq![c.index]);
    let h = old_bits(&e.input, c.buf as int, seq![c.index]);
    assert(effects::f32_cell(&e.op, &e.input, c.buf, seq![c.index]));
    assert(element::load(Storage::Bf16, r.init.mem, a) == h);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(spec_bytes_initialized(r.init.mem, a, 2));
    assert(spec_load_u16_le(s.mem, a) == h);
    if let FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } } =
        r.lines[s.pc as int] {
        bf16::lemma_load(r.ctx, s, dst_f, tmp_h, addr_rd, 0);
        assert(spec_current_rd(s, addr_rd) == Ok(a));
        assert(spec_current_f(spec_next_state(r.lines, r.ctx, s), dst_f) == Ok(h * 65536));
    }
}

/// In particular, the physical word and mathematical value agree without
/// inferring an address from either the bits or their decoded real.
pub proof fn lemma_operand(
    r: Run,
    e: weighted::Environment,
    id: ValueId,
    frame: Seq<Value>,
    k: nat,
    word: int,
)
    requires
        r.bound(e),
        r.supplies(e, id, frame, k, word),
    ensures
        spec_is_next(r.lines, r.ctx, r.before(k)),
        Storage::F32.finite(word),
        e.at(frame, id) == Value::Real(exact(Storage::F32.decode(word))),
        weighted::denotes(e.at(frame, id), Cut::point(Storage::F32.decode(word))),
{
    hide(expr::eval_node);
    hide(spec_step);
    hide(input_valid);
    let c = source(e, frame, id)->Some_0;
    lemma_read(e, frame, id, c);
    lemma_fetched(r, e, k, word, c);
    lemma_widen_value(old_bits(&e.input, c.buf as int, seq![c.index]));
    let x = Storage::F32.decode(word);
    lemma_point(x);
    lemma_abs_point(x);
    lemma_point(abs(x));
    lemma_point_order(abs(x), abs(x));
}

/// An event belonging to a different cell cannot supply this read, even if
/// it is a legal load of an identical word. This includes reusing a previous
/// key's event when the two reference indices differ.
pub proof fn lemma_wrong_cell(
    r: Run,
    e: weighted::Environment,
    id: ValueId,
    frame: Seq<Value>,
    k: nat,
    word: int,
    expected: Cell,
    other: Cell,
    ev: MemoryEvent,
)
    requires
        r.bound(e),
        source(e, frame, id) == Some(expected),
        r.event(k) == Some(ev),
        ownership::event_at(&e.op, &e.input, r.ctx, ev, other.buf, seq![other.index]),
        expected != other,
    ensures
        !r.supplies(e, id, frame, k, word),
{
    hide(input_valid);
    hide(spec_step_mem_event);
    hide(expr::eval_node);
    if r.supplies(e, id, frame, k, word) {
        ownership::lemma_unique_owner(
            &e.op,
            &e.input,
            r.params,
            r.ctx,
            r.init.mem,
            expected.buf,
            seq![expected.index],
            other.buf,
            seq![other.index],
            ev.addr,
        );
    }
}

pub open spec fn frame(e: weighted::Environment, key: int, acc: Value) -> Seq<Value> {
    seq![Value::Int(key), acc] + e.locals
}

/// The independent samples need only describe V at the seed. Prove the
/// same V for every valid accumulator, as required by both fold evaluations.
/// The physical weights still incur `mismatch` in `lemma_ordered_quotient`.
pub proof fn lemma_ordered(
    r: Run,
    loads: Seq<nat>,
    steps: Seq<Step>,
    e: weighted::Environment,
    sums: weighted::Sums,
    xs: Samples,
    lo: int,
    hi: int,
)
    requires
        r.bound(e),
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        loads.len() == steps.len() == hi - lo,
        admissible(r.ctx.target_arch, steps),
        sums.shape(e.nodes),
        forall|i: int|
            0 <= i < steps.len() && !xs.active[lo + i] ==> Storage::F32.decode(
                #[trigger] steps[i].weight,
            ) == 0real,
        forall|key: int|
            lo <= key < hi ==> weighted::denotes(
                #[trigger] e.at(frame(e, key, Value::Real(exact(0real))), sums.value),
                xs.values[key],
            ),
        forall|key: int, acc: Value|
            lo <= key < hi && value_valid(acc) ==> {
                let w = Quantity::exact(xs.term(key, Cut::point(0real)).mass);
                &&& Quantity::read(#[trigger] e.at(frame(e, key, acc), sums.mass.term)) == Some(w)
                &&& Quantity::read(#[trigger] e.at(frame(e, key, acc), sums.weight)) == Some(w)
            },
        forall|i: int, acc: Value|
            0 <= i < steps.len() && value_valid(acc) ==> #[trigger] r.supplies(
                e,
                sums.value,
                frame(e, lo + i, acc),
                loads[i],
                steps[i].value,
            ),
    ensures
        ordered(r.ctx.target_arch, steps, xs, lo, hi),
        sums.paired(e, xs, lo, hi),
{
    hide(expr::eval_node);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(Step::allowed);
    hide(Run::supplies);
    hide(input_valid);
    let zero = Value::Real(exact(0real));
    assert forall|i: int| 0 <= i < steps.len() implies {
        let s = #[trigger] steps[i];
        &&& Cut::point(Storage::F32.decode(s.value)) == xs.values[lo + i]
        &&& !xs.active[lo + i] ==> Storage::F32.decode(s.weight) == 0real
    } by {
        let f = frame(e, lo + i, zero);
        lemma_operand(r, e, sums.value, f, loads[i], steps[i].value);
        assert(weighted::denotes(e.at(f, sums.value), xs.values[lo + i]));
    }
    assert forall|key: int, acc: Value|
        lo <= key < hi && value_valid(acc) implies #[trigger] sums.leaves(e, xs, key, acc) by {
        let i = key - lo;
        let f = frame(e, key, acc);
        lemma_operand(r, e, sums.value, f, loads[i], steps[i].value);
        assert(Cut::point(Storage::F32.decode(steps[i].value)) == xs.values[key]);
    }
}

} // verus!
