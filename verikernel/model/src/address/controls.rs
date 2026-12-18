//! Concrete three-instruction executions, with the PC distinct from the dynamic step index.
//!
//! Compare `nonzero_offset_load` and `unit_stride_same_value_store`: two
//! different index calculations reach the same bytes. Then contrast a base
//! addition wrapping to zero with a word crossing the address-space limit.
//! These are local steps from a supplied state, not executions from entry.
use super::*;

verus! {

spec fn lines(stride: u32, store: bool) -> Seq<FlatPtxLine> {
    let index = Reg32 { id: 0 };
    let tmp = Reg64 { id: 1 };
    let dst = Reg64 { id: 2 };
    let word = RegF32 { id: 0 };
    let offset = if stride == 1 {
        KernelInst::CvtU64U32 { dst_rd: tmp, src_r: index }
    } else {
        KernelInst::MulWideU32 {
            dst_rd: tmp,
            lhs_r: index,
            rhs_u32: U32Operand::Imm { val: stride },
        }
    };
    let access = if store {
        KernelInst::StGlobalF32 { addr_rd: dst, val_f: word }
    } else {
        KernelInst::LdGlobalF32 { dst_f: word, addr_rd: dst }
    };
    seq![
        FlatPtxLine::Label { id: 1 },
        FlatPtxLine::Inst { inst: offset },
        FlatPtxLine::Inst {
            inst: KernelInst::AddU64 { dst_rd: dst, lhs_rd: Reg64 { id: 0 }, rhs_rd: tmp },
        },
        FlatPtxLine::Inst { inst: access },
    ]
}

spec fn memory() -> Map<int, int> {
    spec_store_u32_le(Map::empty(), 8, 0x12345678)
}

// Return the state *before* the access, with the effect of its next step
// specified by f32_access_effects. Start at PC 1 and dynamic step 11, so
// the transfer is at PC 3 and step 13. Neither address instruction consumes
// a scalar choice: the next scalar ordinal is still 5.
proof fn access(
    ctx: ThreadContext,
    b: u64,
    i: u32,
    stride: u32,
    store: bool,
    source: Option<int>,
    mem: Map<int, int>,
) -> (u: ThreadState)
    requires
        source is Some ==> 0 <= source->Some_0 < 4294967296,
        spec_mem_well_formed(mem),
    ensures
        u.pc == 3,
        u.scalar_ordinal == 5,
        u.mem == mem,
        u.f == seq![source],
        ({
            let addr = spec_wrap64(b + i * stride);
            let code = lines(stride, store);
            &&& spec_current_rd(u, Reg64 { id: 2 }) == Ok(addr)
            &&& f32_access_effects(
                u,
                addr,
                RegF32 { id: 0 },
                store,
                13,
                spec_step(code, ctx, u),
                spec_step_mem_event(code, ctx, u, 13),
            )
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(f32_access_effects);
    let code = lines(stride, store);
    let s = ThreadState {
        pc: 1,
        scalar_ordinal: 5,
        p: Seq::empty(),
        h: Seq::empty(),
        r: seq![Some(i as int)],
        // Seed both scratch slots with old values. The access must use
        // the newly calculated address, not a preloaded destination.
        rd: seq![Some(b as int), Some(99int), Some(100int)],
        f: seq![source],
        mem,
    };
    assert(spec_state_well_formed(s));
    lemma_indexed_f32_access(
        code,
        ctx,
        s,
        11,
        Reg64 { id: 0 },
        Reg32 { id: 0 },
        Reg64 { id: 1 },
        Reg64 { id: 2 },
        stride,
        RegF32 { id: 0 },
        store,
        b as int,
        i as int,
    );
    spec_trace_state_after(code, ctx, s, 2)
}

// 4 + 1 * 4 reaches byte 8; little-endian reconstruction puts 0x78 in
// the low byte. Success says nothing about the intended vector extent.
// For example, with singleton In and Out based at 4 and 8, index 1 would
// read Out (if initialized), then a matching indexed store based at 8
// would write [12, 16), outside both. Index 0 instead addresses 4 and 8.
// effects::f32_accesses_allowed distinguishes these cases, not spec_step.
proof fn nonzero_offset_load(ctx: ThreadContext) {
    hide(spec_step);
    hide(spec_step_mem_event);
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let u = access(ctx, 4, 1, 4, false, None, memory());
    let code = lines(4, false);
    assert(spec_step(code, ctx, u) == StepOutcome::Next(
        ThreadState { pc: 4, f: seq![Some(0x12345678int)], ..u },
    )) by {
        assert(u.f.update(0, Some(0x12345678int)) =~= seq![Some(0x12345678int)]);
    }
    assert(spec_step_mem_event(code, ctx, u, 13) == Some(
        MemoryEvent {
            step_index: 13,
            pc: 3,
            is_write: false,
            addr: 8,
            width: 4,
            bytes: seq![0x78int, 0x56int, 0x34int, 0x12int],
        },
    ));
}

// 4 + 4 * 1 also reaches 8, using conversion rather than multiplication.
// The memory maps compare equal, yet there is a write to count. A diff of
// initial and final bytes would miss this event.
proof fn unit_stride_same_value_store(ctx: ThreadContext) {
    hide(spec_step);
    hide(spec_step_mem_event);
    let u = access(ctx, 4, 4, 1, true, Some(0x12345678int), memory());
    let code = lines(1, true);
    assert(spec_store_u32_le(u.mem, 8, 0x12345678) =~= u.mem);
    assert(spec_step(code, ctx, u) == StepOutcome::Next(ThreadState { pc: 4, ..u }));
    assert(spec_step_mem_event(code, ctx, u, 13) == Some(
        MemoryEvent {
            step_index: 13,
            pc: 3,
            is_write: true,
            addr: 8,
            width: 4,
            bytes: seq![0x78int, 0x56int, 0x34int, 0x12int],
        },
    ));
}

// (2^64 - 4) + 4 wraps before the store checks [0, 4). A zero stride
// gives the same event without overflow, even at the largest index. The
// event alone therefore cannot justify a non-wrapping address derivation.
proof fn wrapped_store_and_zero_stride(ctx: ThreadContext) {
    hide(spec_step);
    hide(spec_step_mem_event);
    let wrapped = access(ctx, 18446744073709551612, 1, 4, true, Some(0x12345678int), Map::empty());
    let zero = access(ctx, 0, u32::MAX, 0, true, Some(0x12345678int), Map::empty());
    let event = MemoryEvent {
        step_index: 13,
        pc: 3,
        is_write: true,
        addr: 0,
        width: 4,
        bytes: spec_u32_le_bytes(0x12345678),
    };
    assert(!wrapped.mem.dom().contains(0));
    assert(spec_current_rd(wrapped, Reg64 { id: 2 }) == Ok(0int));
    assert(spec_step_mem_event(lines(4, true), ctx, wrapped, 13) == Some(event));
    assert(spec_step_mem_event(lines(0, true), ctx, zero, 13) == Some(event));
}

proof fn faulting_accesses(ctx: ThreadContext) {
    hide(spec_step);
    hide(spec_step_mem_event);
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let load = lines(4, false);
    let store = lines(4, true);
    let missing = access(ctx, 4, 1, 4, false, None, memory().remove(10));
    assert(spec_step(load, ctx, missing) == StepOutcome::Faulted(
        missing,
        StepFault::UninitializedRead { addr: 10 },
    ));
    assert(spec_step_mem_event(load, ctx, missing, 13) == None);
    let no_source = access(ctx, 4, 1, 4, true, None, memory());
    assert(spec_step(store, ctx, no_source) == StepOutcome::Faulted(
        no_source,
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 },
    ));
    assert(spec_step_mem_event(store, ctx, no_source, 13) == None);
    // Keep the source absent. Misalignment at 9 takes precedence over
    // that missing source. At u64::MAX even alignment loses precedence:
    // the four-byte span itself cannot wrap to finish at low addresses.
    let misaligned = access(ctx, 5, 1, 4, true, None, memory());
    assert(spec_step(store, ctx, misaligned) == StepOutcome::Faulted(
        misaligned,
        StepFault::MisalignedAccess { addr: 9, align_bytes: 4 },
    ));
    assert(spec_step_mem_event(store, ctx, misaligned, 13) == None);
    let crossing = access(ctx, u64::MAX, 0, 4, true, None, memory());
    assert(spec_step(store, ctx, crossing) == StepOutcome::Faulted(
        crossing,
        StepFault::AddressOutOfRange { addr: u64::MAX as int, width_bytes: 4 },
    ));
    assert(spec_step_mem_event(store, ctx, crossing, 13) == None);
}

} // verus!
