//! The address and source range are independent of the F32 word read by the FMA.
use super::*;

verus! {

pub open spec fn declared(e: weighted::Environment, row: indexed::Row) -> bool {
    let b = row.buffer as int;
    &&& b < e.op.domain.buffers@.len()
    &&& buffer_shape(&e.op, &e.input, b) == seq![row.length as int]
    &&& e.op.domain.buffers@[b].value_range matches Some(range) && {
        &&& -1real <= real_dy(range.lo)
        &&& real_dy(range.hi) <= 1real
    }
}

pub open spec fn cell(row: indexed::Row, d: int) -> Cell {
    Cell { buf: row.buffer, index: row.base + d }
}

impl Definition {
    pub open spec fn load(self, r: Run, e: weighted::Environment, c: Cell, consumer: nat) -> bool {
        let s = r.before(self.at);
        &&& s.pc < r.lines.len()
        &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f, .. },
        } && dst_f == self.reg
        &&& live::original(r, e, self.at, c)
        &&& trace::clear(r, self.at, consumer, self.reg)
    }

    pub open spec fn supplied(
        self,
        r: Run,
        e: weighted::Environment,
        row: indexed::Row,
        d: int,
        consumer: nat,
    ) -> bool {
        let w = self.word(r);
        &&& self.reaches(r, consumer)
        &&& r.fetched(e, self.at, w, cell(row, d))
        &&& w == row.bits(e, d) * 65536
        &&& r.event(self.at) matches Some(ev) && {
            &&& !ev.is_write && ev.step_index == self.at && ev.width == 2
            &&& ev.addr == element::at(&e.op, r.ctx, row.buffer, seq![row.base + d])
            &&& ev.bytes[0] + 256 * ev.bytes[1] == row.bits(e, d)
        }
    }
}

pub(in crate::hardware::scalar::residual::accumulation::pairing) proof fn range(
    e: weighted::Environment,
    row: indexed::Row,
    d: int,
)
    requires
        input_valid(&e.op, &e.input),
        declared(e, row),
        expr::buffer_dtype_at(&e.op, row.buffer as int) == Storage::Bf16,
        expr::readable_buffer(&e.op, row.buffer as int),
        effects::f32_cell(&e.op, &e.input, row.buffer, seq![row.base + d]),
    ensures
        Storage::Bf16.finite(row.bits(e, d)),
        abs(row.decoded(e, d)) <= 1real,
{
    hide(verimath_model::opspec::semantics::well_formed);
    hide(constraints_hold);
    let b = row.buffer as int;
    let p = seq![row.base + d];
    let t = (e.input.tensors)(row.buffer);
    assert(buffer_input_ok(&e.op, &e.input, b));
    assert(inside(buffer_shape(&e.op, &e.input, b), p));
    assert(row.bits(e, d) == (t.at)(p));
    assert(input_bits_value_ok(Storage::Bf16, (t.at)(p), e.op.domain.buffers@[b].value_range));
}

/// Extract a committed read before asking the old-image lemma which word it was.
pub proof fn lemma_supply(
    r: Run,
    e: weighted::Environment,
    row: indexed::Row,
    d: int,
    src: Definition,
    consumer: nat,
)
    requires
        r.bound(e),
        declared(e, row),
        src.load(r, e, cell(row, d), consumer),
        trace::path(r, consumer + 1),
    ensures
        src.supplied(r, e, row, d, consumer),
        Storage::F32.finite(src.word(r)),
        Storage::F32.decode(src.word(r)) == row.decoded(e, d),
        abs(row.decoded(e, d)) <= 1real,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_step_mem_event);
    hide(input_valid);
    hide(cvt_f32_bf16);
    let k = src.at;
    let s = r.before(k);
    let ev = r.event(k)->Some_0;
    lemma_step_mem_event_fields(r.lines, r.ctx, s, k, ev);
    assert(!ev.is_write);
    let h = spec_load_u16_le(s.mem, ev.addr);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(k + 1)));
    assert(spec_current_f(r.before(k + 1), src.reg) == Ok(h * 65536));
    assert(spec_next_state(r.lines, r.ctx, s) == r.before(k + 1));
    lemma_fetched(r, e, k, src.word(r), cell(row, d));
    assert(h == row.bits(e, d));
    lemma_carry(r, src, consumer);
    range(e, row, d);
    lemma_widen_value(h);
}

/// Two different reference coordinates cannot reuse a dynamic load or its
/// address, regardless of whether their BF16 encodings happen to coincide.
pub proof fn lemma_distinct(r: Run, e: weighted::Environment, a: Cell, b: Cell, i: nat, j: nat)
    requires
        r.bound(e),
        a != b,
        live::original(r, e, i, a),
        live::original(r, e, j, b),
    ensures
        i != j,
        r.event(i)->Some_0.addr != r.event(j)->Some_0.addr,
{
    hide(input_valid);
    hide(spec_step_mem_event);
    let addr = r.event(i)->Some_0.addr;
    if addr == r.event(j)->Some_0.addr {
        ownership::lemma_unique_owner(
            &e.op,
            &e.input,
            r.params,
            r.ctx,
            r.init.mem,
            a.buf,
            seq![a.index],
            b.buf,
            seq![b.index],
            addr,
        );
    }
}

} // verus!
