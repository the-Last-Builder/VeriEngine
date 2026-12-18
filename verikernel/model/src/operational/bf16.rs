//! Operand-level semantics for the two global BF16 instruction pairs. As in
//! `spec_exec_inst`, the caller advances PC on success and retains the input
//! state on fault. Only `Ok` carries a committed access, including a same-value
//! store. The fetched step projects state and events from this result.
use super::scalar::*;
use super::*;
use crate::hardware::scalar::*;
use crate::hardware::*;
use verimath_model::number::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;

verus! {

// The scratch register is a destination, not an input. Check its bounds
// before reading the address, then check range before alignment.
pub open spec fn spec_address(s: ThreadState, tmp_h: Reg16, addr_rd: Reg64) -> Result<
    int,
    StepFault,
> {
    if tmp_h.id >= s.h.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::H16, id: tmp_h.id })
    } else {
        match spec_current_rd(s, addr_rd) {
            Err(f) => Err(f),
            Ok(addr) => if addr < 0 || addr + 2 > 18446744073709551616 {
                Err(StepFault::AddressOutOfRange { addr, width_bytes: 2 })
            } else if addr % 2 != 0 {
                Err(StepFault::MisalignedAccess { addr, align_bytes: 2 })
            } else {
                Ok(addr)
            },
        }
    }
}

/// `LdGlobalBf16ToF32`: the exact conversion has a singleton result or is
/// unsupported. No stream entry is consumed, even for a subnormal or -0.
pub open spec fn spec_load(
    ctx: ThreadContext,
    s: ThreadState,
    dst_f: RegF32,
    tmp_h: Reg16,
    addr_rd: Reg64,
    step_index: nat,
) -> Result<(ThreadState, MemoryEvent), StepFault> {
    if dst_f.id >= s.f.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: dst_f.id })
    } else {
        match spec_address(s, tmp_h, addr_rd) {
            Err(f) => Err(f),
            Ok(addr) => match spec_first_uninit_byte(s.mem, addr, 2) {
                Some(bad) => Err(StepFault::UninitializedRead { addr: bad }),
                None => {
                    let lo = s.mem[addr] % 256;
                    let hi = s.mem[addr + 1] % 256;
                    let h = spec_load_u16_le(s.mem, addr);
                    let y = h * 65536;
                    if cvt_f32_bf16(ctx.target_arch, h).allows(y) {
                        let t = ThreadState {
                            h: s.h.update(tmp_h.id as int, Some(h)),
                            f: s.f.update(dst_f.id as int, Some(y)),
                            ..s
                        };
                        Ok(
                            (
                                t,
                                MemoryEvent {
                                    step_index,
                                    pc: s.pc,
                                    is_write: false,
                                    addr,
                                    width: 2,
                                    bytes: seq![lo, hi],
                                },
                            ),
                        )
                    } else {
                        Err(StepFault::UnsupportedScalar)
                    }
                },
            },
        }
    }
}

/// `StGlobalF32AsBf16`: both the scratch write and the access use the same
/// resolved word. Only the conversion reads the request at the old ordinal.
pub open spec fn spec_store(
    ctx: ThreadContext,
    s: ThreadState,
    addr_rd: Reg64,
    tmp_h: Reg16,
    val_f: RegF32,
    step_index: nat,
) -> Result<(ThreadState, MemoryEvent), StepFault> {
    match spec_address(s, tmp_h, addr_rd) {
        Err(f) => Err(f),
        Ok(addr) => match spec_current_f(s, val_f) {
            Err(f) => Err(f),
            Ok(x) => match spec_resolve_scalar(
                cvt_rn_bf16_f32(ctx.target_arch, x),
                (ctx.scalar_choices)(s.scalar_ordinal),
            ) {
                Err(f) => Err(f),
                Ok(h) => {
                    let lo = h % 256;
                    let hi = h / 256;
                    let t = ThreadState {
                        scalar_ordinal: s.scalar_ordinal + 1,
                        h: s.h.update(tmp_h.id as int, Some(h)),
                        mem: s.mem.insert(addr, lo).insert(addr + 1, hi),
                        ..s
                    };
                    Ok(
                        (
                            t,
                            MemoryEvent {
                                step_index,
                                pc: s.pc,
                                is_write: true,
                                addr,
                                width: 2,
                                bytes: seq![lo, hi],
                            },
                        ),
                    )
                },
            },
        },
    }
}

/// All faults precede commit. For initialized bytes, success is equivalent
/// to permission for the exact widening; no other F32 code can be permitted.
pub proof fn lemma_load(
    ctx: ThreadContext,
    s: ThreadState,
    dst_f: RegF32,
    tmp_h: Reg16,
    addr_rd: Reg64,
    index: nat,
)
    ensures
        ({
            let r = spec_load(ctx, s, dst_f, tmp_h, addr_rd, index);
            if dst_f.id >= s.f.len() {
                r == Err(StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: dst_f.id })
            } else {
                match spec_address(s, tmp_h, addr_rd) {
                    Err(f) => r == Err(f),
                    Ok(a) => if !s.mem.dom().contains(a) {
                        r == Err(StepFault::UninitializedRead { addr: a })
                    } else if !s.mem.dom().contains(a + 1) {
                        r == Err(StepFault::UninitializedRead { addr: a + 1 })
                    } else {
                        let h = spec_load_u16_le(s.mem, a);
                        let profile = cvt_f32_bf16(ctx.target_arch, h);
                        &&& r is Ok <==> profile.allows(h * 65536)
                        &&& r is Err ==> profile is Unsupported && r == Err(
                            StepFault::UnsupportedScalar,
                        )
                        &&& forall|y: int| #[trigger]
                            profile.allows(y) ==> y == h * 65536 && r is Ok
                    },
                }
            }
        }),
        spec_load(ctx, s, dst_f, tmp_h, addr_rd, index) matches Ok((t, e)) ==> {
            let a = e.addr;
            let h = e.bytes[0] + 256 * e.bytes[1];
            &&& dst_f.id < s.f.len() && tmp_h.id < s.h.len()
            &&& spec_current_rd(s, addr_rd) == Ok(a)
            &&& 0 <= a && a + 2 <= 18446744073709551616 && a % 2 == 0
            &&& spec_bytes_initialized(s.mem, a, 2)
            &&& s.mem.dom().contains(a) && s.mem.dom().contains(a + 1)
            &&& e.pc == s.pc && e.step_index == index && !e.is_write && e.width == 2
                && e.bytes.len() == 2
            &&& e.bytes[0] == s.mem[a] % 256 && e.bytes[1] == s.mem[a + 1] % 256
            &&& spec_mem_well_formed(s.mem) ==> e.bytes[0] == s.mem[a] && e.bytes[1] == s.mem[a + 1]
            &&& t.h[tmp_h.id as int] == Some(h) && spec_current_f(t, dst_f) == Ok(h * 65536)
            &&& cvt_f32_bf16(ctx.target_arch, h).allows(h * 65536)
            &&& t == (ThreadState {
                h: s.h.update(tmp_h.id as int, Some(h)),
                f: s.f.update(dst_f.id as int, Some(h * 65536)),
                ..s
            })
            &&& t.mem == s.mem && t.pc == s.pc && t.scalar_ordinal == s.scalar_ordinal
            &&& spec_same_register_shape(s, t)
            &&& spec_state_well_formed(s) ==> spec_state_well_formed(t)
        },
{
    reveal_with_fuel(spec_first_uninit_byte, 3);
    if let Ok((t, e)) = spec_load(ctx, s, dst_f, tmp_h, addr_rd, index) {
        let a = e.addr;
        lemma_first_uninit_byte_none_iff_initialized(s.mem, a, 2);
        let h = spec_load_u16_le(s.mem, a);
        assert(0 <= h < 65536);
        if spec_state_well_formed(s) {
            lemma_opt_seq_bounded_update(s.h, tmp_h.id as int, h, 65536);
            lemma_opt_seq_bounded_update(s.f, dst_f.id as int, h * 65536, 4294967296);
        }
    }
}

// Use the existing half-conversion theorem through the low half of a packed
// pair to establish nonemptiness for *every* castable source, not just examples.
proof fn lemma_narrowing(arch: TargetArch, x: int, request: int)
    ensures
        ({
            let r = spec_resolve_scalar(cvt_rn_bf16_f32(arch, x), request);
            &&& r is Ok <==> packed::castable(x)
            &&& r == Err(StepFault::UnsupportedScalar) <==> !Storage::F32.finite(x)
            &&& r == Err(StepFault::ExceptionalScalar) <==> Storage::F32.finite(x)
                && !packed::castable(x)
            &&& r matches Ok(h) ==> 0 <= h < 65536 && packed::rounded(arch, x, h)
        }),
{
    let profile = cvt_rn_bf16_f32(arch, x);
    lemma_resolve_scalar(profile, request);
    if Storage::F32.finite(x) {
        lemma_binary_value(Storage::F32, x);
        if packed::castable(x) {
            let word = packed::lemma_packed_exists(arch, x, x);
            assert(profile.allows(word % 65536));
        }
    }
    vstd::set_lib::lemma_int_range(0, 65536);
}

/// Exact failure classification, independent of the stream. At valid operands
/// every allowed word can be realized by changing just the current request.
pub proof fn lemma_store_choices(
    ctx: ThreadContext,
    s: ThreadState,
    addr_rd: Reg64,
    tmp_h: Reg16,
    val_f: RegF32,
    index: nat,
    y: int,
)
    ensures
        ({
            let r = spec_store(ctx, s, addr_rd, tmp_h, val_f, index);
            match (spec_address(s, tmp_h, addr_rd), spec_current_f(s, val_f)) {
                (Err(f), _) | (Ok(_), Err(f)) => r == Err(f),
                (Ok(a), Ok(x)) => {
                    let profile = cvt_rn_bf16_f32(ctx.target_arch, x);
                    let replay = spec_with_choices(
                        ctx,
                        |k: nat|
                            if k == s.scalar_ordinal {
                                y
                            } else {
                                (ctx.scalar_choices)(k)
                            },
                    );
                    &&& r is Ok <==> packed::castable(x)
                    &&& r == Err(StepFault::UnsupportedScalar) <==> !Storage::F32.finite(x)
                    &&& r == Err(StepFault::ExceptionalScalar) <==> Storage::F32.finite(x)
                        && !packed::castable(x)
                    &&& profile.allows(y) <==> (spec_store(
                        replay,
                        s,
                        addr_rd,
                        tmp_h,
                        val_f,
                        index,
                    ) matches Ok((t, e)) && {
                        &&& t.h[tmp_h.id as int] == Some(y)
                        &&& t.mem[a] + 256 * t.mem[a + 1] == y
                        &&& e.bytes[0] + 256 * e.bytes[1] == y
                    })
                },
            }
        }),
{
    hide(cvt_rn_bf16_f32);
    if let Ok(x) = spec_current_f(s, val_f) {
        lemma_narrowing(ctx.target_arch, x, (ctx.scalar_choices)(s.scalar_ordinal));
        lemma_resolve_scalar(cvt_rn_bf16_f32(ctx.target_arch, x), y);
    }
}

/// The event is tied to both the pre-state source and the two initialized
/// post-state bytes. Every other byte, including holes, keeps its old status.
pub proof fn lemma_store_effects(
    ctx: ThreadContext,
    s: ThreadState,
    addr_rd: Reg64,
    tmp_h: Reg16,
    val_f: RegF32,
    index: nat,
)
    ensures
        spec_store(ctx, s, addr_rd, tmp_h, val_f, index) matches Ok((t, e)) ==> {
            let a = e.addr;
            let h = e.bytes[0] + 256 * e.bytes[1];
            &&& tmp_h.id < s.h.len() && spec_current_rd(s, addr_rd) == Ok(a)
            &&& 0 <= a && a + 2 <= 18446744073709551616 && a % 2 == 0
            &&& e.pc == s.pc && e.step_index == index && e.is_write && e.width == 2 && e.bytes.len()
                == 2
            &&& 0 <= e.bytes[0] < 256 && 0 <= e.bytes[1] < 256
            &&& spec_current_f(s, val_f) matches Ok(x) && {
                let profile = cvt_rn_bf16_f32(ctx.target_arch, x);
                &&& spec_resolve_scalar(profile, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(h)
                &&& profile.allows(h) && packed::rounded(ctx.target_arch, x, h)
            }
            &&& t.h[tmp_h.id as int] == Some(h)
            &&& t.mem.dom().contains(a) && t.mem.dom().contains(a + 1)
            &&& t.mem[a] == e.bytes[0] && t.mem[a + 1] == e.bytes[1]
            &&& spec_bytes_initialized(t.mem, a, 2) && spec_load_u16_le(t.mem, a) == h
            &&& forall|k: int|
                k < a || a + 2 <= k ==> {
                    &&& #[trigger] t.mem.dom().contains(k) == s.mem.dom().contains(k)
                    &&& s.mem.dom().contains(k) ==> t.mem[k] == s.mem[k]
                }
            &&& t == (ThreadState {
                h: s.h.update(tmp_h.id as int, Some(h)),
                scalar_ordinal: s.scalar_ordinal + 1,
                mem: s.mem.insert(a, h % 256).insert(a + 1, h / 256),
                ..s
            })
            &&& t.pc == s.pc && t.scalar_ordinal == s.scalar_ordinal + 1
            &&& spec_same_register_shape(s, t)
            &&& spec_state_well_formed(s) ==> spec_state_well_formed(t)
        },
{
    hide(cvt_rn_bf16_f32);
    if let Ok((t, e)) = spec_store(ctx, s, addr_rd, tmp_h, val_f, index) {
        let x = spec_current_f(s, val_f)->Ok_0;
        let request = (ctx.scalar_choices)(s.scalar_ordinal);
        let profile = cvt_rn_bf16_f32(ctx.target_arch, x);
        lemma_narrowing(ctx.target_arch, x, request);
        lemma_resolve_scalar(profile, request);
        let h = spec_resolve_scalar(profile, request)->Ok_0;
        assert(h == h % 256 + 256 * (h / 256));
        reveal_with_fuel(spec_bytes_initialized, 3);
        if spec_state_well_formed(s) {
            lemma_opt_seq_bounded_update(s.h, tmp_h.id as int, h, 65536);
            assert forall|k: int| #[trigger] t.mem.dom().contains(k) implies 0 <= k
                < 18446744073709551616 && 0 <= t.mem[k] < 256 by {
                if k != e.addr && k != e.addr + 1 {
                    assert(s.mem.dom().contains(k));
                }
            }
        }
    }
}

spec fn sample(addr: int, x: int, mem: Map<int, int>) -> ThreadState {
    ThreadState {
        pc: 7,
        scalar_ordinal: 3,
        rd: seq![Some(addr)],
        f: seq![Some(x)],
        ..spec_initial_state_for_counts(0, 1, 0, 1, 1, mem)
    }
}

proof fn operand_and_access_faults() {
    let ctx = ex_zero_context();
    let h = Reg16 { id: 0 };
    let bad = Reg16 { id: 1 };
    let f = ex_f(0);
    let rd = ex_rd(0);
    let s = sample(2, 0, map![2int => 7int]);
    let bad_h = StepFault::OperandOutOfRange { bank: RegisterBank::H16, id: 1 };
    assert(spec_load(ctx, s, f, bad, rd, 0) == Err(bad_h));
    assert(spec_store(ctx, s, rd, bad, f, 0) == Err(bad_h));
    let bad_f = StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: 1 };
    assert(spec_load(ctx, s, ex_f(1), h, rd, 0) == Err(bad_f));
    assert(spec_store(ctx, s, rd, h, ex_f(1), 0) == Err(bad_f));
    let empty = spec_initial_state_for_counts(0, 1, 0, 1, 1, Map::empty());
    assert(spec_load(ctx, empty, f, h, rd, 0) == Err(
        StepFault::UninitializedRegister { bank: RegisterBank::R64, id: 0 },
    ));
    assert(spec_store(ctx, spec_set_rd(empty, 0, 2), rd, h, f, 0) == Err(
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 },
    ));
    lemma_load(ctx, s, f, h, rd, 0);
    assert(spec_load(ctx, s, f, h, rd, 0) == Err(StepFault::UninitializedRead { addr: 3 }));
    let odd = sample(3, 0, Map::empty());
    let unaligned = StepFault::MisalignedAccess { addr: 3, align_bytes: 2 };
    assert(spec_load(ctx, odd, f, h, rd, 0) == Err(unaligned));
    assert(spec_store(ctx, odd, rd, h, f, 0) == Err(unaligned));
    let end = 18446744073709551615int;
    let past = sample(end, 0, Map::empty());
    let overflow = StepFault::AddressOutOfRange { addr: end, width_bytes: 2 };
    assert(spec_load(ctx, past, f, h, rd, 0) == Err(overflow));
    assert(spec_store(ctx, past, rd, h, f, 0) == Err(overflow));
}

proof fn exact_load_and_nonfinite() {
    reveal(vstd::arithmetic::power::pow);
    let ctx = ex_zero_context();
    let h = Reg16 { id: 0 };
    let a = 18446744073709551614int;
    let s = sample(a, 0, map![a => 1int, a + 1 => 0int]);
    assert(Storage::Bf16.finite(1) && spec_hw_f32_finite(
        spec_hw_profile(TargetArch::Sm90a),
        binary_value(Storage::F32, 65536),
    ) && !Storage::Bf16.finite(0x7f80)) by (compute);
    lemma_load(ctx, s, ex_f(0), h, ex_rd(0), 12);
    assert(spec_load(ctx, s, ex_f(0), h, ex_rd(0), 12) matches Ok((t, e)) && {
        &&& t.h[0] == Some(1int) && t.f[0] == Some(65536int)
        &&& e.addr == a && e.bytes[0] == 1 && e.bytes[1] == 0 && e.step_index == 12
        &&& t.scalar_ordinal == 3 && spec_with_pc(t, s.pc + 1).pc == 8
    });
    let inf = sample(0, 0, map![0int => 128int, 1int => 127int]);
    lemma_load(ctx, inf, ex_f(0), h, ex_rd(0), 0);
    assert(spec_load(ctx, inf, ex_f(0), h, ex_rd(0), 0) == Err(StepFault::UnsupportedScalar));
}

proof fn conversion_examples()
    ensures
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f808000).allows(0x3f80),
        !cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f808000).allows(0x3f81),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80008000).allows(0x8000),
        !cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80008000).allows(0),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80000000).allows(0x8000),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x7f7fffff) is Exceptional,
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x7f800000) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let u = Storage::Bf16;
        let p = spec_hw_profile(TargetArch::Sm90a);
        let tie = binary_value(t, 0x3f808000);
        let tiny = binary_value(t, 0x80008000);
        let zero = binary_value(t, 0x80000000);
        let high = binary_value(t, 0x7f7fffff);
        &&& t.sign_bit() == 0x80000000
        &&& t.finite(0x3f808000) && u.castable(tie.num as real / tie.den as real)
        &&& rn_cell(u, 0x3f80, tie, false) && !rn_cell(u, 0x3f81, tie, false)
        &&& spec_hw_bf16_cast_axiom(p, tie, binary_value(u, 0x3f80))
        &&& t.finite(0x80008000) && u.castable(tiny.num as real / tiny.den as real)
        &&& rn_cell(u, 0x8000, tiny, true) && !rn_cell(u, 0, tiny, true)
        &&& spec_hw_bf16_cast_axiom(p, tiny, binary_value(u, 0x8000))
        &&& t.finite(0x80000000) && u.castable(zero.num as real / zero.den as real)
        &&& rn_cell(u, 0x8000, zero, true)
        &&& spec_hw_bf16_cast_axiom(p, zero, binary_value(u, 0x8000))
        &&& t.finite(0x7f7fffff) && !u.castable(high.num as real / high.den as real)
        &&& !t.finite(0x7f800000)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

}

proof fn narrowing_and_frame() {
    hide(cvt_rn_bf16_f32);
    conversion_examples();
    let ctx = spec_with_choices(
        ex_zero_context(),
        |k: nat|
            if k == 3 {
                0x3f80int
            } else {
                -1int
            },
    );
    let h = Reg16 { id: 0 };
    let s = sample(2, 0x3f808000, map![1int => 17int, 4int => 43int]);
    lemma_store_effects(ctx, s, ex_rd(0), h, ex_f(0), 9);
    assert(spec_store(ctx, s, ex_rd(0), h, ex_f(0), 9) matches Ok((t, e)) && {
        &&& t.h[0] == Some(0x3f80int) && t.scalar_ordinal == 4
        &&& t.mem[1] == 17 && t.mem[2] == 128 && t.mem[3] == 63 && t.mem[4] == 43
        &&& e.bytes[0] == 128 && e.bytes[1] == 63 && e.pc == 7 && e.step_index == 9
    });
    let wrong = spec_with_choices(ctx, |_: nat| 0x3f81int);
    lemma_store_effects(wrong, s, ex_rd(0), h, ex_f(0), 9);
    lemma_resolve_scalar(cvt_rn_bf16_f32(ctx.target_arch, 0x3f808000), 0x3f81);
    assert(spec_store(wrong, s, ex_rd(0), h, ex_f(0), 9) matches Ok((t, e)) && t.h[0] != Some(
        0x3f81int,
    ));
    let neg = spec_with_choices(ctx, |_: nat| 0x8000int);
    let a = 18446744073709551614int;
    let tiny = sample(a, 0x80008000, Map::empty());
    assert(spec_store(neg, tiny, ex_rd(0), h, ex_f(0), 0) matches Ok((t, e)) && {
        &&& t.h[0] == Some(0x8000int) && t.mem[a] == 0 && t.mem[a + 1] == 128
    });
    let zero = sample(a, 0x80000000, map![a => 0int, a + 1 => 128int]);
    assert(spec_store(neg, zero, ex_rd(0), h, ex_f(0), 0) matches Ok((t, e)) && {
        &&& t.h[0] == Some(0x8000int) && e.is_write && e.bytes[0] == 0 && e.bytes[1] == 128
    });
    let high = sample(0, 0x7f7fffff, Map::empty());
    let inf = sample(0, 0x7f800000, Map::empty());
    assert(spec_store(ctx, high, ex_rd(0), h, ex_f(0), 0) == Err(StepFault::ExceptionalScalar));
    assert(spec_store(ctx, inf, ex_rd(0), h, ex_f(0), 0) == Err(StepFault::UnsupportedScalar));
}

// Two fetched instructions at the top halfword. Both events are required
// even though the store rewrites the same signed zero.
proof fn fetched_round_trip() {
    hide(cvt_rn_bf16_f32);
    reveal(vstd::arithmetic::power::pow);
    conversion_examples();
    assert(Storage::Bf16.finite(0x8000) && spec_hw_f32_finite(
        spec_hw_profile(TargetArch::Sm90a),
        binary_value(Storage::F32, 0x80000000),
    )) by (compute);
    let h = Reg16 { id: 0 };
    let a = 18446744073709551614int;
    let ctx = spec_with_choices(ex_zero_context(), |_: nat| 0x8000int);
    let input = spec_with_pc(sample(a, 1, map![a=>0int,a+1=>128int]), 0);
    let ld = KernelInst::LdGlobalBf16ToF32 { dst_f: ex_f(0), tmp_h: h, addr_rd: ex_rd(0) };
    let st = KernelInst::StGlobalF32AsBf16 { addr_rd: ex_rd(0), tmp_h: h, val_f: ex_f(0) };
    let lines = seq![ex_inst(ld), ex_inst(st), FlatPtxLine::Ret];
    let mid = spec_next_state(lines, ctx, input);
    let end = spec_next_state(lines, ctx, mid);
    lemma_load(ctx, input, ex_f(0), h, ex_rd(0), 17);
    assert(spec_step(lines, ctx, input) == StepOutcome::Next(mid));
    assert(mid.h[0] == Some(0x8000int) && mid.f[0] == Some(0x80000000int) && mid.scalar_ordinal
        == 3);
    lemma_store_effects(ctx, mid, ex_rd(0), h, ex_f(0), 18);
    assert(spec_step(lines, ctx, mid) == StepOutcome::Next(end));
    let rd = MemoryEvent {
        pc: 0,
        step_index: 17,
        is_write: false,
        addr: a,
        width: 2,
        bytes: seq![0int, 128int],
    };
    let wr = MemoryEvent { pc: 1, step_index: 18, is_write: true, ..rd };
    assert(end.mem =~= input.mem);
    assert(end.h[0] == Some(0x8000int) && end.scalar_ordinal == 4 && end.pc == 2);
    assert(spec_step_mem_event(lines, ctx, input, 17) == Some(rd));
    assert(spec_step_mem_event(lines, ctx, mid, 18) == Some(wr));
    reveal_with_fuel(spec_collect_trace_events_from, 3);
    assert(spec_collect_trace_events_from(lines, ctx, input, 17, 2) =~= seq![rd, wr]);
}

proof fn fetched_failures() {
    hide(cvt_rn_bf16_f32);
    conversion_examples();
    let ctx = ex_zero_context();
    let h = Reg16 { id: 0 };
    let lines = seq![
        ex_inst(KernelInst::StGlobalF32AsBf16 { addr_rd: ex_rd(0), tmp_h: h, val_f: ex_f(0) }),
    ];
    let inf = spec_with_pc(sample(0, 0x7f800000, Map::empty()), 0);
    let bad = ThreadState { h: Seq::empty(), ..inf };
    let odd = spec_with_pc(sample(1, 0x7f800000, Map::empty()), 0);
    assert(spec_step(lines, ctx, inf) == StepOutcome::Faulted(inf, StepFault::UnsupportedScalar));
    assert(spec_step(lines, ctx, bad) == StepOutcome::Faulted(
        bad,
        StepFault::OperandOutOfRange { bank: RegisterBank::H16, id: 0 },
    ));
    assert(spec_step(lines, ctx, odd) == StepOutcome::Faulted(
        odd,
        StepFault::MisalignedAccess { addr: 1, align_bytes: 2 },
    ));
    lemma_faulted_step_no_event(lines, ctx, inf, 31);
    lemma_faulted_step_no_event(lines, ctx, bad, 31);
    lemma_faulted_step_no_event(lines, ctx, odd, 31);
    let ld = seq![
        ex_inst(KernelInst::LdGlobalBf16ToF32 { dst_f: ex_f(0), tmp_h: h, addr_rd: ex_rd(0) }),
    ];
    let absent = ThreadState { mem: map![0int=>2int], ..inf };
    lemma_load(ctx, absent, ex_f(0), h, ex_rd(0), 19);
    assert(spec_step(ld, ctx, absent) == StepOutcome::Faulted(
        absent,
        StepFault::UninitializedRead { addr: 1 },
    ));
    lemma_faulted_step_no_event(ld, ctx, absent, 19);
}

} // verus!
