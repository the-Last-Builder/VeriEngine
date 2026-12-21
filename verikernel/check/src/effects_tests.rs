//! Construct a Vec-backed OpSpec and pointer declaration under Verus only. The program
//! broadcasts the protected first element of a two-word InOut vector to its second element.
mod copy;
mod fma;
mod shared;

use crate::model_proofs::effects::core::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::global_effects::isolated_traces;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreParamDecl, CoreParamKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::unit_observation;
use verimath_model::opspec::expr::{access_at, buffer_dtype_at, expr_sort, graph_ordered};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

verus! {

// Each fixture starts with the index and the read of the original input at that index.
const READ_INDEX: ValueId = ValueId { node: 0, output: 0 };

const INPUT_VALUE: ValueId = ValueId { node: 1, output: 0 };

proof fn lemma_f32_pair(s: &OpSpec)
    requires
        s.domain.buffers@.len() == 2,
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[1].dtype == Storage::F32,
    ensures
        cells::words::all(s),
{
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_dtype_at(s, i)
        == Storage::F32 by {
        assert(i == 0 || i == 1);
    }
}

/// The unit judgment must use the same returning trace as the word-level controls.
proof fn lemma_unit_words(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
)
    requires
        cells::words::all(s),
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
    ensures
        unit_observation(s, inp, lines, ctx, init, n) == f32_observation(
            s,
            inp,
            lines,
            ctx,
            init,
            n,
            Storage::F32,
        ),
        ({
            let events = spec_collect_trace_events(lines, ctx, init, n);
            f32_accesses_allowed(s, inp, ctx, events) && f32_store_coverage(s, inp, ctx, events)
                ==> cells::accesses_allowed(s, inp, ctx, events) && cells::store_coverage(
                s,
                inp,
                ctx,
                events,
            )
        }),
{
    lemma_singleton_completion(s, inp, lines, ctx, init, n, Storage::F32);
    let traces = isolated_traces(lines, seq![ctx], init, seq![n]);
    let after = spec_trace_state_after(lines, ctx, init, n).mem;
    crate::model_proofs::effects_ownership::words::lemma_observation(
        s,
        inp,
        ctx,
        after,
        traces,
        Storage::F32,
    );
}

proof fn lemma_singleton_accesses(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
)
    requires
        s.domain.buffers@.len() == 2,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        !null_slot_protected_at(s, 1),
        buffer_shape(s, inp, 0) == seq![1int],
        buffer_shape(s, inp, 1) == seq![1int],
        events.len() == 2,
        !events[0].is_write && events[0].addr == ctx.params_u64[0] && events[0].width == 4,
        f32_store_at(events, 1, ctx.params_u64[1] as int),
    ensures
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
{
    hide(buffer_shape);
    let pos = seq![0int];
    assert forall|i: int| #![trigger events[i]] 0 <= i < events.len() implies exists|
        b: u32,
        q: Shape,
    |
        f32_permitted_at(s, inp, ctx, events[i], b, q) by {
        if i == 0 {
            assert(f32_permitted_at(s, inp, ctx, events[i], 0, pos));
        } else {
            assert(i == 1);
            assert(f32_permitted_at(s, inp, ctx, events[i], 1, pos));
        }
    }
    assert forall|b: u32, q: Shape| #[trigger]
        f32_cell(s, inp, b, q) && !protected_location(s, b as int, q) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
            ctx,
            b,
            q,
        ) by {
        assert(b == 1);
        assert(q[0] == 0);
        assert(events[1].is_write && events[1].addr == f32_address(ctx, b, q));
    }
    assert forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write
            && #[trigger] events[j].is_write implies events[i].addr != events[j].addr by {
        assert(i == 0);
    }
}

spec fn context() -> ThreadContext {
    ThreadContext {
        target_arch: verikernel_model::launch::TargetArch::Sm90a,
        scalar_choices: |_: nat| 0int,
        coords: ThreadCoords {
            tid_x: 0,
            tid_y: 0,
            tid_z: 0,
            lane_id: 0,
            cta_x: 0,
            cta_y: 0,
            cta_z: 0,
            ncta_x: 1,
            ncta_y: 1,
            ncta_z: 1,
        },
        params_u32: Map::empty(),
        params_u64: Map::empty().insert(0u32, 16u64),
    }
}

spec fn initial(low: u8) -> ThreadState {
    let mem = Map::empty().insert(16, low as int).insert(17, 0).insert(18, 128).insert(19, 63);
    spec_initial_state_for_counts(0, 0, 0, 3, 1, spec_store_u32_le(mem, 20, 0))
}

spec fn input(low: u8) -> InputState {
    InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |_: u32|
            bit_tensor(
                seq![2int],
                true,
                |p: Shape|
                    if p[0] == 0 {
                        0x3f800000 + low as int
                    } else {
                        0
                    },
            ),
    }
}

proof fn lemma_initial(low: u8)
    ensures
        spec_state_well_formed(initial(low)),
        spec_bytes_initialized(initial(low).mem, 16, 4),
        spec_bytes_initialized(initial(low).mem, 20, 4),
        spec_load_u32_le(initial(low).mem, 16) == 0x3f800000 + low as int,
        spec_load_u32_le(initial(low).mem, 20) == 0,
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    let mem = initial(low).mem;
    assert forall|a: int| #[trigger] mem.dom().contains(a) implies 0 <= a < 18446744073709551616
        && 0 <= mem[a] < 256 by {
        assert(16 <= a < 24);
    }
}

proof fn lemma_binding(s: &OpSpec, params: Seq<CoreParamDecl>, low: u8)
    requires
        well_formed(s),
        s.domain.dims@.len() == 0,
        s.domain.scalars@.len() == 0,
        s.domain.constraints@.len() == 0,
        s.domain.buffers@.len() == 1,
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[0].shape@ == seq![Extent::Const { val: 2 }],
        s.domain.buffers@[0].value_range is None,
        s.domain.buffers@[0].elem_invariant is None,
        s.effects.access@ == seq![Access::InOut],
        params.len() == 1,
        params[0].param_id == 0,
        params[0].kind == (CoreParamKind::Ptr { buf_id: 0 }),
    ensures
        f32_binding(s, &input(low), params, context(), initial(low).mem),
        buffer_shape(s, &input(low), 0) == seq![2int],
{
    let inp = input(low);
    let ctx = context();
    let mem = initial(low).mem;
    lemma_initial(low);
    assert(buffer_shape(s, &inp, 0) =~= seq![2int]);
    lemma2_to64();
    assert(pow2(31) == 0x80000000);
    assert(pow2(32) == 0x100000000);
    assert(Storage::F32.sign_bit() == 0x80000000);
    assert((0x3f800000 + low as int) % 0x80000000 == 0x3f800000 + low as int);
    assert(Storage::F32.finite(0x3f800000 + low as int));
    assert(Storage::F32.finite(0));
    assert(buffer_input_ok(s, &inp, 0));
    assert(input_valid(s, &inp));
    assert forall|b: u32, p: Shape| #[trigger] f32_cell(s, &inp, b, p) implies {
        let addr = f32_address(ctx, b, p);
        &&& spec_bytes_initialized(mem, addr, 4)
        &&& spec_load_u32_le(mem, addr) == old_bits(&inp, b as int, p)
    } by {
        assert(b == 0 && (p[0] == 0 || p[0] == 1));
    }
}

// Omitting the store skips the required update; a second store can target either word or the
// first unowned address. All variants execute the same load from the bound parameter.
spec fn broadcast_lines(stores: nat, extra: u64) -> Seq<FlatPtxLine> {
    let base = Reg64 { id: 0 };
    let dst = Reg64 { id: 1 };
    let other = Reg64 { id: 2 };
    let value = RegF32 { id: 0 };
    let prefix = seq![
        FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: base, param_id: 0 } },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f: value, addr_rd: base } },
        FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd: dst, lhs_rd: base, imm64: 4 } },
        FlatPtxLine::Inst {
            inst: KernelInst::AddU64Imm { dst_rd: other, lhs_rd: base, imm64: extra },
        },
    ];
    let store = FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: dst, val_f: value } };
    let second = FlatPtxLine::Inst {
        inst: KernelInst::StGlobalF32 { addr_rd: other, val_f: value },
    };
    prefix + if stores == 0 {
        seq![FlatPtxLine::Ret]
    } else if stores == 1 {
        seq![store, FlatPtxLine::Ret]
    } else {
        seq![store, second, FlatPtxLine::Ret]
    }
}

// The first pair reads exactly the protected word. Hide the vector's
// concrete initialization once the byte facts have been established.
proof fn lemma_read_word(lines: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState, word: int)
    requires
        2 <= lines.len(),
        lines[0] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamU64 { dst_rd: Reg64 { id: 0 }, param_id: 0 },
        }),
        lines[1] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { dst_f: RegF32 { id: 0 }, addr_rd: Reg64 { id: 0 } },
        }),
        s.pc == 0 && s.rd.len() == 3 && s.f.len() == 1,
        ctx.params_u64.dom().contains(0u32) && ctx.params_u64[0u32] == 16,
        spec_bytes_initialized(s.mem, 16, 4),
        spec_load_u32_le(s.mem, 16) == word,
    ensures
        ({
            let t = spec_next_state(lines, ctx, s);
            let u = spec_next_state(lines, ctx, t);
            &&& spec_is_next(lines, ctx, s) && spec_step_mem_event(lines, ctx, s, 0) == None
            &&& spec_is_next(lines, ctx, t) && spec_step_mem_event(lines, ctx, t, 1) == Some(
                MemoryEvent {
                    step_index: 1,
                    pc: 1,
                    addr: 16,
                    width: 4,
                    is_write: false,
                    bytes: spec_mem_bytes_le(s.mem, 16),
                },
            )
            &&& u.pc == 2 && u.rd.len() == 3 && spec_current_rd(u, Reg64 { id: 0 }) == Ok(16int)
            &&& u.mem == s.mem && spec_current_f(u, RegF32 { id: 0 }) == Ok(word)
        }),
{
    hide(spec_load_u32_le);
    hide(spec_mem_bytes_le);
    lemma_first_uninit_byte_none_iff_initialized(s.mem, 16, 4);
    let t = spec_next_state(lines, ctx, s);
    assert(t.pc == 1 && t.rd[0] == Some(16int));
}

// The two address calculations share a source register, not a memory access.
proof fn lemma_offset(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    dst: u32,
    offset: u64,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64Imm {
                dst_rd: Reg64 { id: dst },
                lhs_rd: Reg64 { id: 0 },
                imm64: offset,
            },
        }),
        dst < s.rd.len(),
        offset <= 8,
        spec_current_rd(s, Reg64 { id: 0 }) == Ok(16int),
    ensures
        spec_step(lines, ctx, s) == StepOutcome::Next(
            spec_with_pc(spec_set_rd(s, dst, 16 + offset as int), s.pc + 1),
        ),
        spec_step_mem_event(lines, ctx, s, s.pc) == None,
{
}

proof fn lemma_load_prefix(low: u8, stores: nat, extra: u64)
    requires
        stores <= 2,
        extra == 0 || extra == 4 || extra == 8,
    ensures
        ({
            let lines = broadcast_lines(stores, extra);
            let ctx = context();
            let s = initial(low);
            let t = spec_next_state(lines, ctx, s);
            let u = spec_next_state(lines, ctx, t);
            let v = spec_next_state(lines, ctx, u);
            let w = spec_next_state(lines, ctx, v);
            &&& spec_is_next(lines, ctx, s) && spec_step_mem_event(lines, ctx, s, 0) == None
            &&& spec_is_next(lines, ctx, t) && spec_step_mem_event(lines, ctx, t, 1) == Some(
                MemoryEvent {
                    step_index: 1,
                    pc: 1,
                    addr: 16,
                    width: 4,
                    is_write: false,
                    bytes: spec_mem_bytes_le(s.mem, 16),
                },
            )
            &&& spec_is_next(lines, ctx, u) && spec_step_mem_event(lines, ctx, u, 2) == None
            &&& spec_is_next(lines, ctx, v) && spec_step_mem_event(lines, ctx, v, 3) == None
            &&& w.pc == 4 && w.mem == s.mem
            &&& spec_current_rd(w, Reg64 { id: 1 }) == Ok(20int)
            &&& spec_current_rd(w, Reg64 { id: 2 }) == Ok(16 + extra as int)
            &&& spec_current_f(w, RegF32 { id: 0 }) == Ok(0x3f800000 + low as int)
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_load_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_bytes_initialized);
    hide(spec_state_well_formed);
    hide(spec_store_u32_le);
    let lines = broadcast_lines(stores, extra);
    let ctx = context();
    let s = initial(low);
    let word = 0x3f800000 + low as int;
    lemma_initial(low);
    lemma_read_word(lines, ctx, s, word);
    let t = spec_next_state(lines, ctx, s);
    let u = spec_next_state(lines, ctx, t);
    lemma_offset(lines, ctx, u, 1, 4);
    let v = spec_next_state(lines, ctx, u);
    lemma_offset(lines, ctx, v, 2, extra);
}

// Replacing a word with its existing bytes leaves even the map domain unchanged.
proof fn lemma_same_store(mem: Map<int, int>, addr: int, word: int)
    requires
        spec_bytes_initialized(mem, addr, 4),
        mem[addr] == word % 256,
        mem[addr + 1] == (word / 256) % 256,
        mem[addr + 2] == (word / 65536) % 256,
        mem[addr + 3] == (word / 16777216) % 256,
    ensures
        spec_store_u32_le(mem, addr, word) == mem,
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(spec_store_u32_le(mem, addr, word) =~= mem);
}

proof fn lemma_copy_bytes(low: u8, extra: u64)
    requires
        extra == 0 || extra == 4 || extra == 8,
    ensures
        ({
            let word = 0x3f800000 + low as int;
            let mem = initial(low).mem;
            let first = spec_store_u32_le(mem, 20, word);
            let second = spec_store_u32_le(first, 16 + extra as int, word);
            &&& spec_u32_le_bytes(word) == spec_mem_bytes_le(mem, 16)
            &&& spec_load_u32_le(mem, 16) == word
            &&& spec_load_u32_le(first, 16) == word && spec_load_u32_le(first, 20) == word
            &&& spec_load_u32_le(second, 16) == word && spec_load_u32_le(second, 20) == word
            &&& extra == 0 ==> first == second
        }),
{
    let word = 0x3f800000 + low as int;
    let mem = initial(low).mem;
    let first = spec_store_u32_le(mem, 20, word);
    assert(word % 256 == low as int);
    assert((word / 256) % 256 == 0);
    assert((word / 65536) % 256 == 128);
    assert((word / 16777216) % 256 == 63);
    assert(spec_u32_le_bytes(word) =~= spec_mem_bytes_le(mem, 16));
    reveal_with_fuel(spec_bytes_initialized, 5);
    lemma_initial(low);
    assert(spec_load_u32_le(first, 16) == word);
    assert(spec_load_u32_le(first, 20) == word);
    if extra == 0 {
        lemma_same_store(first, 16, word);
    } else if extra == 4 {
        lemma_same_store(first, 20, word);
    } else {
        assert(extra == 8);
        let second = spec_store_u32_le(first, 24, word);
        assert(spec_load_u32_le(second, 16) == spec_load_u32_le(first, 16));
        assert(spec_load_u32_le(second, 20) == spec_load_u32_le(first, 20));
    }
}

// Prove a single store frame before composing the suffix. The next
// address and source survive even a write that replaces identical bytes.
proof fn lemma_store_word(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    reg: u32,
    addr: int,
    word: int,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd: Reg64 { id: reg }, val_f: RegF32 { id: 0 } },
        }),
        spec_current_rd(s, Reg64 { id: reg }) == Ok(addr),
        spec_current_f(s, RegF32 { id: 0 }) == Ok(word),
        0 <= addr && addr + 4 <= 18446744073709551616 && addr % 4 == 0,
    ensures
        spec_step(lines, ctx, s) == StepOutcome::Next(
            ThreadState { pc: s.pc + 1, mem: spec_store_u32_le(s.mem, addr, word), ..s },
        ),
        spec_step_mem_event(lines, ctx, s, s.pc) == Some(
            MemoryEvent {
                pc: s.pc,
                step_index: s.pc,
                addr,
                width: 4,
                is_write: true,
                bytes: spec_u32_le_bytes(word),
            },
        ),
{
    hide(spec_store_u32_le);
    hide(spec_u32_le_bytes);
    lemma_write_event_from_store_operands(
        lines,
        ctx,
        s,
        s.pc,
        Reg64 { id: reg },
        RegF32 { id: 0 },
        addr,
        word,
    );
}

proof fn lemma_store_suffix(low: u8, stores: nat, extra: u64, w: ThreadState)
    requires
        stores <= 2,
        extra == 0 || extra == 4 || extra == 8,
        w.pc == 4,
        w.mem == initial(low).mem,
        spec_current_rd(w, Reg64 { id: 1 }) == Ok(20int),
        spec_current_rd(w, Reg64 { id: 2 }) == Ok(16 + extra as int),
        spec_current_f(w, RegF32 { id: 0 }) == Ok(0x3f800000 + low as int),
    ensures
        ({
            let lines = broadcast_lines(stores, extra);
            let ctx = context();
            let after = spec_trace_state_after(lines, ctx, w, stores);
            let events = spec_collect_trace_events_from(lines, ctx, w, 4, stores);
            &&& spec_trace_ends(lines, ctx, w, stores, StepOutcome::Terminated(after))
            &&& spec_step(lines, ctx, after) == StepOutcome::Terminated(after)
            &&& events.len() == stores
            &&& stores > 0 ==> f32_store_at(events, 0, 20)
            &&& stores == 2 ==> f32_store_at(events, 1, 16 + extra as int)
            &&& stores > 0 ==> spec_load_u32_le(after.mem, 20) == 0x3f800000 + low as int
            &&& spec_load_u32_le(after.mem, 16) == 0x3f800000 + low as int
            &&& stores == 2 && extra == 0 ==> events[1].bytes == spec_mem_bytes_le(w.mem, 16)
        }),
{
    hide(initial);
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_u32_le_bytes);
    hide(spec_mem_bytes_le);
    // Keep even the zero-store case local to the two words. Unfolding the
    // initial state's whole-memory invariant here couples it to every store.
    lemma_copy_bytes(low, extra);
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_trace_state_after, 3);
    reveal_with_fuel(spec_collect_trace_events_from, 3);
    let lines = broadcast_lines(stores, extra);
    let ctx = context();
    let s = initial(low);
    let word = 0x3f800000 + low as int;
    let after = spec_trace_state_after(lines, ctx, w, stores);
    if stores > 0 {
        lemma_store_word(lines, ctx, w, 1, 20, word);
        let x = spec_next_state(lines, ctx, w);
        assert(x.pc == 5 && x.mem == spec_store_u32_le(s.mem, 20, word));
        assert(spec_load_u32_le(x.mem, 20) == word);
        if stores == 2 {
            lemma_store_word(lines, ctx, x, 2, 16 + extra as int, word);
            let y = spec_next_state(lines, ctx, x);
            assert(y.pc == 6 && y.mem == spec_store_u32_le(x.mem, 16 + extra as int, word));
            assert(after == y);
        }
    }
    assert(spec_step(lines, ctx, after) == StepOutcome::Terminated(after));
}

proof fn lemma_broadcast_trace(low: u8, stores: nat, extra: u64)
    requires
        stores <= 2,
        extra == 0 || extra == 4 || extra == 8,
    ensures
        ({
            let lines = broadcast_lines(stores, extra);
            let ctx = context();
            let state = initial(low);
            let n = 4 + stores;
            let events = spec_collect_trace_events(lines, ctx, state, n);
            let mem = spec_trace_state_after(lines, ctx, state, n).mem;
            &&& spec_trace_events(lines, ctx, state, n, events)
            &&& spec_trace_outcome(lines, ctx, state, n) is Terminated
            &&& events.len() == stores + 1
            &&& !events[0].is_write && events[0].addr == 16 && events[0].width == 4
            &&& stores > 0 ==> f32_store_at(events, 1, 20)
            &&& stores == 2 ==> f32_store_at(events, 2, 16 + extra as int)
            &&& stores > 0 ==> spec_load_u32_le(mem, 20) == 0x3f800000 + low as int
            &&& spec_load_u32_le(mem, 16) == 0x3f800000 + low as int
            &&& stores == 2 && extra == 0 ==> events[2].bytes == events[0].bytes
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(broadcast_lines);
    hide(initial);
    reveal_with_fuel(spec_trace_ends, 5);
    reveal_with_fuel(spec_trace_state_after, 5);
    reveal_with_fuel(spec_collect_trace_events_from, 5);
    let lines = broadcast_lines(stores, extra);
    let ctx = context();
    let s = initial(low);
    let t = spec_next_state(lines, ctx, s);
    let u = spec_next_state(lines, ctx, t);
    let v = spec_next_state(lines, ctx, u);
    let w = spec_next_state(lines, ctx, v);
    lemma_load_prefix(low, stores, extra);
    lemma_store_suffix(low, stores, extra, w);
    let after = spec_trace_state_after(lines, ctx, w, stores);
    assert(spec_trace_state_after(lines, ctx, s, 4 + stores) == after);
    assert(spec_trace_ends(lines, ctx, s, 4 + stores, StepOutcome::Terminated(after)));
    let events = spec_collect_trace_events(lines, ctx, s, 4 + stores);
    let rest = spec_collect_trace_events_from(lines, ctx, w, 4, stores);
    assert(events == seq![spec_step_mem_event(lines, ctx, t, 1)->Some_0] + rest);
}

proof fn lemma_broadcast_accesses(s: &OpSpec, inp: InputState, events: Seq<MemoryEvent>)
    requires
        s.domain.buffers@.len() == 1,
        buffer_shape(s, &inp, 0) == seq![2int],
        s.effects.access@ == seq![Access::InOut],
        s.effects.null_slot_protected@ == seq![true],
        events.len() == 2,
        !events[0].is_write,
        events[0].addr == 16,
        events[0].width == 4,
        f32_store_at(events, 1, 20),
    ensures
        f32_accesses_allowed(s, &inp, context(), events),
{
    hide(buffer_shape);
    let ctx = context();
    assert(inside(seq![2int], seq![0int]));
    assert(inside(seq![2int], seq![1int]));
    assert(f32_permitted_at(s, &inp, ctx, events[0], 0, seq![0int]));
    assert(f32_permitted_at(s, &inp, ctx, events[1], 0, seq![1int]));
    assert forall|i: int| #![trigger events[i]] 0 <= i < events.len() implies exists|
        b: u32,
        p: Shape,
    |
        f32_permitted_at(s, &inp, ctx, events[i], b, p) by {
        if i == 0 {
            assert(f32_permitted_at(s, &inp, ctx, events[i], 0, seq![0int]));
        } else {
            assert(i == 1);
            assert(f32_permitted_at(s, &inp, ctx, events[i], 0, seq![1int]));
        }
    }
    assert(f32_accesses_allowed(s, &inp, ctx, events));
}

proof fn lemma_broadcast_coverage(s: &OpSpec, inp: InputState, events: Seq<MemoryEvent>)
    requires
        s.domain.buffers@.len() == 1,
        buffer_shape(s, &inp, 0) == seq![2int],
        s.effects.access@ == seq![Access::InOut],
        s.effects.null_slot_protected@ == seq![true],
        events.len() == 2,
        !events[0].is_write,
        events[0].addr == 16,
        events[0].width == 4,
        f32_store_at(events, 1, 20),
    ensures
        f32_store_coverage(s, &inp, context(), events),
{
    hide(buffer_shape);
    let ctx = context();
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, &inp, b, p) && !protected_location(s, b as int, p) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
            ctx,
            b,
            p,
        ) by {
        assert(b == 0);
        assert(inside(seq![2int], p));
        assert(0 <= p[0] < 2);
        assert(p[0] == 1);
        assert(events[1].addr == f32_address(ctx, b, p));
    }
    assert forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write
            && #[trigger] events[j].is_write implies events[i].addr != events[j].addr by {
        assert(i == 0);
    }
    assert(f32_store_coverage(s, &inp, ctx, events));
}

proof fn lemma_broadcast_effects(s: &OpSpec, params: Seq<CoreParamDecl>, low: u8)
    requires
        f32_binding(s, &input(low), params, context(), initial(low).mem),
        params.len() == 1,
        buffer_shape(s, &input(low), 0) == seq![2int],
        s.effects.access@ == seq![Access::InOut],
        s.effects.null_slot_protected@ == seq![true],
    ensures
        ({
            let ex = f32_observation(
                s,
                &input(low),
                broadcast_lines(1, 0),
                context(),
                initial(low),
                5,
                Storage::F32,
            );
            &&& effects_satisfied(s, &input(low), &ex)
            &&& (ex.bits)(0, seq![0int]) == 0x3f800000 + low as int
            &&& (ex.bits)(0, seq![1int]) == 0x3f800000 + low as int
            &&& (ex.writes)(0, seq![0int]) == 0 && (ex.writes)(0, seq![1int]) == 1
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(broadcast_lines);
    hide(initial);
    hide(spec_load_u32_le);
    hide(input_valid);
    hide(f32_write_indices);
    hide(f32_store_coverage);
    hide(f32_accesses_allowed);
    let lines = broadcast_lines(1, 0);
    let inp = input(low);
    let ctx = context();
    let state = initial(low);
    let events = spec_collect_trace_events(lines, ctx, state, 5);
    lemma_initial(low);
    lemma_broadcast_trace(low, 1, 0);
    lemma_broadcast_accesses(s, inp, events);
    lemma_broadcast_coverage(s, inp, events);
    lemma_f32_trace_effects(s, &inp, params, lines, ctx, state, 5, events, Storage::F32);
}

proof fn lemma_broadcast_violations(
    s: &OpSpec,
    params: Seq<CoreParamDecl>,
    low: u8,
    stores: nat,
    extra: u64,
)
    requires
        f32_binding(s, &input(low), params, context(), initial(low).mem),
        params.len() == 1,
        buffer_shape(s, &input(low), 0) == seq![2int],
        s.effects.access@ == seq![Access::InOut],
        s.effects.null_slot_protected@ == seq![true],
        stores == 0 || stores == 2,
        extra == 0 || extra == 4 || extra == 8,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(broadcast_lines);
    hide(initial);
    hide(spec_load_u32_le);
    hide(input_valid);
    let lines = broadcast_lines(stores, extra);
    let inp = input(low);
    let ctx = context();
    let state = initial(low);
    let n = 4 + stores;
    let events = spec_collect_trace_events(lines, ctx, state, n);
    let ex = f32_observation(s, &inp, lines, ctx, state, n, Storage::F32);
    lemma_broadcast_trace(low, stores, extra);
    assert(spec_trace_outcome(lines, ctx, state, n) is Terminated);
    if stores == 0 || extra == 4 {
        if stores == 0 {
            assert forall|i: int| !f32_store_at(events, i, 20) by {
                if 0 <= i < events.len() {
                    assert(i == 0);
                }
            }
        } else {
            assert(f32_store_at(events, 1, 20) && f32_store_at(events, 2, 20));
        }
        lemma_f32_write_violation(
            s,
            &inp,
            lines,
            ctx,
            state,
            n,
            events,
            Storage::F32,
            0,
            seq![1int],
        );
        assert(!effects_satisfied(s, &inp, &ex));
        assert(!f32_store_coverage(s, &inp, ctx, events)) by {
            assert(f32_cell(s, &inp, 0, seq![1int]));
        }
    } else if extra == 0 {
        assert(events[2].bytes == events[0].bytes);
        assert((ex.bits)(0, seq![0int]) == old_bits(&inp, 0, seq![0int]));
        assert(f32_store_at(events, 2, 16));
        lemma_f32_write_violation(
            s,
            &inp,
            lines,
            ctx,
            state,
            n,
            events,
            Storage::F32,
            0,
            seq![0int],
        );
        assert(!effects_satisfied(s, &inp, &ex));
        assert(!f32_accesses_allowed(s, &inp, ctx, events)) by {
            if f32_accesses_allowed(s, &inp, ctx, events) {
                let (b, p) = choose|b: u32, p: Shape|
                    f32_permitted_at(s, &inp, ctx, events[2], b, p);
                assert(b == 0 && p[0] == 0);
            }
        }
    } else {
        assert(events[2].addr == 24 && f32_end(s, &inp, ctx, 0) == 24);
        lemma_f32_unowned_byte(s, &inp, params, ctx, state.mem, events, 2, 24);
        assert(!f32_accesses_allowed(s, &inp, ctx, events));
    }
}

/// All 256 low bytes give distinct positive, finite F32 inputs starting at 1.0.
fn protected_broadcast(low: u8) {
    let s = OpSpec {
        domain: Domain {
            dims: vec![],
            scalars: vec![],
            constraints: vec![],
            buffers:
                vec![BufferDecl { dtype: Storage::F32, shape: vec![Extent::Const { val: 2 }],
                value_range: None, elem_invariant: None }],
        },
        effects: Effects { access: vec![Access::InOut], null_slot_protected: vec![true] },
        math: Math {
            nodes: vec![Expr::IntLit { int_val: 0 }, Expr::Read { buf: 0, index: READ_INDEX }],
            outputs: vec![OutputDef { target: 0, body: INPUT_VALUE }],
        },
        numerics: Numerics {
            mode: Mode::ExactBitwise,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::ExactBits),
            output_tolerance: vec![None],
        },
    };
    let params =
        vec![CoreParamDecl { param_id: 0, name: vec![b'p'], kind: CoreParamKind::Ptr { buf_id: 0 } }];
    proof {
        reveal_with_fuel(expr_sort, 2);
        assert(s.domain.buffers@[0].shape@ =~= seq![Extent::Const { val: 2 }]);
        assert(s.effects.access@ =~= seq![Access::InOut]);
        assert(buffer_well_formed(&s, 0));
        assert(domain_well_formed(&s));
        assert(effects_well_formed(&s));
        assert(numerics_well_formed(&s));
        assert(graph_ordered(s.math.nodes@));
        assert(output_def_well_formed(&s, 0, &s.math.outputs@[0].body));
        assert(math_well_formed(&s));
        lemma_binding(&s, params@, low);
        assert(s.effects.null_slot_protected@ =~= seq![true]);
        lemma_broadcast_effects(&s, params@, low);
        lemma_broadcast_violations(&s, params@, low, 0, 0);
        lemma_broadcast_violations(&s, params@, low, 2, 4);
        lemma_broadcast_violations(&s, params@, low, 2, 0);
        lemma_broadcast_violations(&s, params@, low, 2, 8);
    }
}

} // verus!
