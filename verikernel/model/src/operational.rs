//! Concrete single-thread operational semantics for the canonical flat PTX module.
//!
//! This module defines a pure, total step relation over `FlatPtxLine` and an explicit
//! per-thread `ThreadState`. Operands are always taken from the instruction itself; no
//! proposed trace, witness, or hint supplies values. Unsupported instructions fault with
//! `StepFault::UnsupportedInstruction`, never with a silent no-op.
//!
//! # Supported subset
//!
//! Control flow: `Label`, `Branch`, `BranchIf` (`@p bra` when `!negated`, `@!p bra` when
//! `negated`), and `Ret`. Successful non-branch lines advance the program counter by one;
//! branches resolve their target from the actual `lines` sequence; executing `Ret` yields
//! `Terminated`; fetching outside `[0, lines.len())` and a missing branch target fault.
//!
//! Register and predicate instructions: `LoadParamU32`, `LoadParamU64`, `ReadSpecial`,
//! `MovU32`, `MovF32`, `AddU32`, `SubU32`, `MulLoU32`, `MadLoU32`, `MinU32`, `ShlB32`,
//! `ShrU32`, `AndB32`, `XorB32`, `SelpU32`, `SelpF32`, `CvtU64U32`, `AddU64`, `AddU64Imm`,
//! `OrB64Imm`, `MulWideU32`, and `SetpU32`. Arithmetic is exact modular wrapping on declared
//! widths; bitwise operations are defined arithmetically over 32 or 64 bits and are fully
//! interpreted by the default SMT logic. `ShlB32` and `ShrU32` return zero for shifts of 32 or more.
//! Reading an uninitialized register or predicate faults. Reading an out-of-range register
//! operand faults.
//!
//! F32 arithmetic: explicit `.rn` add, subtract, multiply and fused multiply-add,
//! plus `max.f32`, `ex2.approx.ftz.f32` and `rcp.approx.ftz.f32`, use the
//! target's scalar relations. Non-FTZ `ex2` is unsupported. Each successful arithmetic
//! step consumes one dynamic choice, even on a loop revisit. A
//! definite exceptional result and an unsupported numerical case are distinct faults.
//!
//! Global F32 loads and stores transfer four aligned little-endian bytes.
//! `LdGlobalBf16ToF32` and `StGlobalF32AsBf16` transfer two aligned bytes and
//! write the real halfword scratch register. Widening is exact; narrowing
//! consumes one dynamic choice. The first absent input byte faults. A store
//! initializes every byte it transfers. Other instructions outside this
//! subset fault with `UnsupportedInstruction`; see `spec_supported_inst`.
//!
//! Successful global memory reads and writes are recorded as ordered `MemoryEvent` values by
//! `spec_step_mem_event` and `spec_trace_events`. Events are derived only from the fetched
//! instruction, the guard that selected it, and pre-state operands for steps that actually
//! commit; no caller-supplied event list is trusted and a store is never inferred from a
//! before/after memory diff. A successful store commits a write event even when it rewrites
//! identical bytes. `spec_trace_events` is defined only for finite runs ending after `n`
//! successful `Next` steps and one non-`Next` step, exactly like `spec_trace_ends`. A faulted
//! step commits no event, and divergent runs without such a finite endpoint have no trace
//! relation witness; no termination or progress assumption is made.
//!
//! # Fault precedence and state preservation
//!
//! All faults return the input state unchanged: no partial register, predicate, memory, or
//! program-counter update is committed. For supported instructions with a destination,
//! a destination bounds fault takes precedence over source faults. Sources are read in
//! instruction field order, left to right, except that `SelpU32` and `SelpF32` validate the
//! predicate operand first, then the `a` and `b` data operands. `BranchIf` resolves its target
//! label before reading its predicate, so a missing label faults even when the predicate
//! would skip the branch. `LdGlobalF32` checks address register validity, address range and 4-byte
//! alignment, then byte initialization. `StGlobalF32` checks the address register, address
//! range and alignment, then the value register. BF16 pairs check the
//! scratch destination before the address and use two-byte alignment.
//!
//! # Bridge for the whole-machine owner
//!
//! This layer intentionally does not define the final kernel contract, multi-thread
//! interleavings, barriers, data-race freedom, authorization/buffer bounds, or operator
//! satisfaction. To connect a canonical module:
//!
//! 1. Use `spec_initial_state_for_program` for each thread (all virtual registers and
//!    predicates begin uninitialized; only `mem` carries initialized bytes) and
//!    `ThreadContext` for that thread's coordinates and parameter bindings.
//!    `lemma_initial_state_well_formed` establishes `spec_state_well_formed` and
//!    `spec_state_reg_counts_match` from `spec_mem_well_formed`.
//! 2. Use `spec_step`, `spec_step_is_next`, `spec_trace_ends`, and the soundness lemmas
//!    `lemma_step_result_well_formed`, `lemma_exec_inst_result_well_formed`,
//!    `lemma_step_next_state_unique`, and `lemma_trace_ends_deterministic`.
//!    `spec_ast_refines_program` gives `spec_branches_well_scoped` (imported from
//!    `machine`), so branch targets in a canonical module resolve; `lemma_find_label_sound`,
//!    `lemma_find_label_from_complete`, and `lemma_branch_target_resolves` connect the two
//!    layers without adding assumptions. `lemma_first_uninit_byte_none_iff_initialized`
//!    states the exact load-initialization condition, and `spec_bytes_initialized` names
//!    the byte set that a load requires before its values enter the trace.
//! 3. Treat `StepFault::UnsupportedInstruction` as an uncovered semantics boundary
//!    (`lemma_unsupported_inst_faults` proves that every instruction outside the subset
//!    faults this way, and `spec_supported_inst` is the exact coverage predicate). Never
//!    interpret unsupported instructions as no-ops or as PASS.
//! 4. Compose per-thread results only after adding the required inter-thread memory,
//!    synchronization, and specification obligations at a higher layer. This layer does
//!    not assert final-kernel correctness or authorize `PASS`.
pub mod bf16;
pub mod prefix;
pub mod scalar;

use crate::ir::*;
use crate::launch::{CmpOp, TargetArch};
use crate::machine::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Faults, Context, Thread State & Step Outcomes
// ============================================================================
/// Typed register bank used in operand faults.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RegisterBank {
    Pred,
    H16,
    R32,
    R64,
    F32,
}

// These are reasons the model cannot advance, not predictions of hardware traps.
// In particular, an unsupported opcode never reaches the numerical model; an
// UnsupportedScalar comes from a recognized opcode with no modeled result to use.
/// Explicit fault of one concrete single-thread step.
pub ghost enum StepFault {
    PcOutOfBounds,
    MissingLabel { target_label: u32 },
    OperandOutOfRange { bank: RegisterBank, id: u32 },
    UninitializedRegister { bank: RegisterBank, id: u32 },
    UnboundParam { param_id: u32 },
    UnsupportedInstruction,
    ExceptionalScalar,
    UnsupportedScalar,
    MisalignedAccess { addr: int, align_bytes: int },
    AddressOutOfRange { addr: int, width_bytes: int },
    UninitializedRead { addr: int },
}

// tid is the thread index within its CTA, lane_id the lane within its warp.
// cta gives the block index in the grid; ncta gives grid extents, not last indices.
// spec_read_special projects these fields without deriving one from another or
// checking launch geometry. Compare satisfaction::single_thread_coords.
/// Hardware-coordinate special-register values of one thread.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct ThreadCoords {
    pub tid_x: u32,
    pub tid_y: u32,
    pub tid_z: u32,
    pub lane_id: u32,
    pub cta_x: u32,
    pub cta_y: u32,
    pub cta_z: u32,
    pub ncta_x: u32,
    pub ncta_y: u32,
    pub ncta_z: u32,
}

/// Immutable launch environment and unrestricted numerical choices for this thread.
pub ghost struct ThreadContext {
    pub target_arch: TargetArch,
    // Indexed by scalar_ordinal, not by line number. Even a negative request is
    // legal input to scalar::spec_resolve_scalar, not necessarily a legal result.
    pub scalar_choices: spec_fn(nat) -> int,
    pub coords: ThreadCoords,
    // Keys are parameter IDs, not byte offsets. Binding an ID at one width does
    // not bind it at the other; a load consults only its own map.
    pub params_u32: Map<u32, u32>,
    pub params_u64: Map<u32, u64>,
}

pub open spec fn spec_with_choices(
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
) -> ThreadContext {
    ThreadContext { scalar_choices: choices, ..ctx }
}

/// Mutable concrete per-thread state. Register values are mathematical integers constrained
/// to their declared widths by `spec_state_well_formed`; `None` means uninitialized.
/// `mem` maps each initialized byte address to its byte value in `[0, 256)`.
pub ghost struct ThreadState {
    pub pc: nat,
    /// Number of committed F32 arithmetic instructions, independent of the static PC.
    pub scalar_ordinal: nat,
    // Zero-based IDs are local to each bank: r[0] and f[0] are independent.
    // p holds predicates; h, r and rd hold 16-, 32- and 64-bit words. The f
    // bank holds encodings, so Some(0) is +0, None is not a floating value,
    // and moving a word need not establish that it encodes a finite number.
    pub p: Seq<Option<bool>>,
    pub h: Seq<Option<int>>,
    pub r: Seq<Option<int>>,
    pub rd: Seq<Option<int>>,
    pub f: Seq<Option<int>>,
    pub mem: Map<int, int>,
}

/// Outcome of one step of the single-thread operational semantics.
pub ghost enum StepOutcome {
    Next(ThreadState),
    Terminated(ThreadState),
    Faulted(ThreadState, StepFault),
}

pub open spec fn spec_fault_eq(a: StepFault, b: StepFault) -> bool {
    match (a, b) {
        (StepFault::PcOutOfBounds, StepFault::PcOutOfBounds) => true,
        (
            StepFault::MissingLabel { target_label: la },
            StepFault::MissingLabel { target_label: lb },
        ) => la == lb,
        (
            StepFault::OperandOutOfRange { bank: ba, id: ia },
            StepFault::OperandOutOfRange { bank: bb, id: ib },
        ) => ba == bb && ia == ib,
        (
            StepFault::UninitializedRegister { bank: ba, id: ia },
            StepFault::UninitializedRegister { bank: bb, id: ib },
        ) => ba == bb && ia == ib,
        (StepFault::UnboundParam { param_id: pa }, StepFault::UnboundParam { param_id: pb }) => pa
            == pb,
        (StepFault::UnsupportedInstruction, StepFault::UnsupportedInstruction) => true,
        (StepFault::ExceptionalScalar, StepFault::ExceptionalScalar)
        | (StepFault::UnsupportedScalar, StepFault::UnsupportedScalar) => true,
        (
            StepFault::MisalignedAccess { addr: aa, align_bytes: la },
            StepFault::MisalignedAccess { addr: ab, align_bytes: lb },
        ) => aa == ab && la == lb,
        (
            StepFault::AddressOutOfRange { addr: aa, width_bytes: wa },
            StepFault::AddressOutOfRange { addr: ab, width_bytes: wb },
        ) => aa == ab && wa == wb,
        (StepFault::UninitializedRead { addr: aa }, StepFault::UninitializedRead { addr: ab }) => aa
            == ab,
        _ => false,
    }
}

// Extensional equality (=~=) compares sequences by length and elements and
// maps by domain and values there. An absent byte differs from a stored zero.
// Even with identical data and PC, different ordinals can read different requests.
pub open spec fn spec_state_eq(a: ThreadState, b: ThreadState) -> bool {
    &&& a.pc == b.pc
    &&& a.scalar_ordinal == b.scalar_ordinal
    &&& a.p =~= b.p
    &&& a.h =~= b.h
    &&& a.r =~= b.r
    &&& a.rd =~= b.rd
    &&& a.f =~= b.f
    &&& a.mem =~= b.mem
}

pub open spec fn spec_outcome_eq(a: StepOutcome, b: StepOutcome) -> bool {
    match (a, b) {
        (StepOutcome::Next(x), StepOutcome::Next(y)) => spec_state_eq(x, y),
        (StepOutcome::Terminated(x), StepOutcome::Terminated(y)) => spec_state_eq(x, y),
        (StepOutcome::Faulted(x, fx), StepOutcome::Faulted(y, fy)) => spec_state_eq(x, y)
            && spec_fault_eq(fx, fy),
        _ => false,
    }
}

// ============================================================================
// 2. Concrete Arithmetic & Bitwise Semantics
// ============================================================================
// Intermediate products and differences use unbounded int. The positive modulus
// gives an unsigned residue even for subtraction: 7 - 8 becomes 2^32 - 1.
// Comparisons and right shifts then see this nonnegative word, not signed -1.
pub open spec fn spec_wrap32(x: int) -> int {
    x % 4294967296
}

pub open spec fn spec_wrap64(x: int) -> int {
    x % 18446744073709551616
}

/// Low `bits` bits of the bitwise conjunction of two nonnegative integers, built from
/// exact quotient/remainder by two so the default SMT logic interprets every bit.
pub open spec fn spec_and_low(a: int, b: int, bits: nat) -> int
    decreases bits,
{
    if bits == 0 {
        0
    } else {
        let lo: int = if a % 2 == 1 && b % 2 == 1 {
            1
        } else {
            0
        };
        lo + 2 * spec_and_low(a / 2, b / 2, (bits - 1) as nat)
    }
}

// As for conjunction, process the least significant pair first. Division drops
// that pair; doubling the recursive answer puts the remaining bits back in place.
pub open spec fn spec_xor_low(a: int, b: int, bits: nat) -> int
    decreases bits,
{
    if bits == 0 {
        0
    } else {
        let lo: int = if (a % 2) != (b % 2) {
            1
        } else {
            0
        };
        lo + 2 * spec_xor_low(a / 2, b / 2, (bits - 1) as nat)
    }
}

pub open spec fn spec_or_low(a: int, b: int, bits: nat) -> int
    decreases bits,
{
    if bits == 0 {
        0
    } else {
        let lo: int = if a % 2 == 1 || b % 2 == 1 {
            1
        } else {
            0
        };
        lo + 2 * spec_or_low(a / 2, b / 2, (bits - 1) as nat)
    }
}

pub open spec fn spec_and_b32(a: int, mask: u32) -> int {
    spec_and_low(a, mask as int, 32) % 4294967296
}

pub open spec fn spec_xor_b32(a: int, b: int) -> int {
    spec_xor_low(a, b, 32) % 4294967296
}

// Each left shift discards the outgoing high bit; each unsigned right shift
// drops the low bit by division. Neither wrapper masks the count to five bits:
// shifting 1 left by 32 gives 0, whereas shifting it by 0 gives 1.
pub open spec fn spec_shl_iter(a: int, steps: nat) -> int
    decreases steps,
{
    if steps == 0 {
        a
    } else {
        spec_shl_iter((a * 2) % 4294967296, (steps - 1) as nat)
    }
}

pub open spec fn spec_shl_b32(a: int, shift: u32) -> int {
    if shift >= 32 {
        0
    } else {
        spec_shl_iter(a, shift as nat) % 4294967296
    }
}

pub open spec fn spec_shr_iter(a: int, steps: nat) -> int
    decreases steps,
{
    if steps == 0 {
        a
    } else {
        spec_shr_iter(a / 2, (steps - 1) as nat)
    }
}

pub open spec fn spec_shr_u32(a: int, shift: u32) -> int {
    if shift >= 32 {
        0
    } else {
        spec_shr_iter(a, shift as nat) % 4294967296
    }
}

pub open spec fn spec_cmp(op: CmpOp, a: int, b: int) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

// ============================================================================
// 3. Byte-Addressed Global Memory
// ============================================================================
/// First byte address in `[addr, addr + width)` missing from the partial byte map.
pub open spec fn spec_first_uninit_byte(mem: Map<int, int>, addr: int, width: nat) -> Option<int>
    decreases width,
{
    if width == 0 {
        None
    } else if !mem.dom().contains(addr) {
        Some(addr)
    } else {
        spec_first_uninit_byte(mem, addr + 1, (width - 1) as nat)
    }
}

/// Every byte in `[addr, addr + width)` is present in the partial byte map.
pub open spec fn spec_bytes_initialized(mem: Map<int, int>, addr: int, width: nat) -> bool
    decreases width,
{
    if width == 0 {
        true
    } else {
        mem.dom().contains(addr) && spec_bytes_initialized(mem, addr + 1, (width - 1) as nat)
    }
}

/// Little-endian 16-bit read. The caller establishes that both bytes exist.
pub open spec fn spec_load_u16_le(mem: Map<int, int>, addr: int) -> int {
    mem[addr] % 256 + 256 * (mem[addr + 1] % 256)
}

// This is a decoder, not a checked load. Map indexing alone does not establish
// membership. spec_load_global_f32 rules out holes first, so a missing byte is
// never interpreted as padding. Bytes 44 33 22 11 (hex) decode to 0x11223344.
/// Little-endian 32-bit read from initialized bytes at `addr`.
pub open spec fn spec_load_u32_le(mem: Map<int, int>, addr: int) -> int {
    (mem[addr] % 256 + (mem[addr + 1] % 256) * 256 + (mem[addr + 2] % 256) * 65536 + (mem[addr + 3]
        % 256) * 16777216) % 4294967296
}

/// Little-endian 32-bit store: each byte insertion initializes that byte address.
pub open spec fn spec_store_u32_le(mem: Map<int, int>, addr: int, word: int) -> Map<int, int> {
    let m0 = mem.insert(addr, word % 256);
    let m1 = m0.insert(addr + 1, (word / 256) % 256);
    let m2 = m1.insert(addr + 2, (word / 65536) % 256);
    m2.insert(addr + 3, (word / 16777216) % 256)
}

// The implication constrains only present keys. Even the empty map qualifies;
// neither allocated buffer ranges nor read/write permissions follow from it.
pub open spec fn spec_mem_well_formed(mem: Map<int, int>) -> bool {
    forall|k: int| #[trigger]
        mem.dom().contains(k) ==> 0 <= k && k < 18446744073709551616 && 0 <= mem[k] && mem[k] < 256
}

// ============================================================================
// 4. Initialization & State Invariants
// ============================================================================
pub open spec fn spec_uninit_ints(n: u32) -> Seq<Option<int>> {
    Seq::new(n as nat, |_i: int| Option::<int>::None)
}

pub open spec fn spec_uninit_preds(n: u32) -> Seq<Option<bool>> {
    Seq::new(n as nat, |_i: int| Option::<bool>::None)
}

pub open spec fn spec_initial_state_for_counts(
    reg_p_count: u32,
    reg_h_count: u32,
    reg_r_count: u32,
    reg_rd_count: u32,
    reg_f_count: u32,
    mem: Map<int, int>,
) -> ThreadState {
    ThreadState {
        pc: 0,
        scalar_ordinal: 0,
        p: spec_uninit_preds(reg_p_count),
        h: spec_uninit_ints(reg_h_count),
        r: spec_uninit_ints(reg_r_count),
        rd: spec_uninit_ints(reg_rd_count),
        f: spec_uninit_ints(reg_f_count),
        mem,
    }
}

pub open spec fn spec_initial_state_for_program(
    prog: &KernelProgram,
    mem: Map<int, int>,
) -> ThreadState {
    spec_initial_state_for_counts(
        prog.reg_p_count,
        prog.reg_h_count,
        prog.reg_r_count,
        prog.reg_rd_count,
        prog.reg_f_count,
        mem,
    )
}

// The trigger tells the solver when to apply the universal bound: a lookup
// seq[i] exposes the fact for that i, provided the index is in range. None
// satisfies the invariant but still faults when read as an operand.
pub open spec fn spec_opt_seq_bounded(seq: Seq<Option<int>>, bound: int) -> bool {
    forall|i: int|
        0 <= i < seq.len() ==> match #[trigger] seq[i] {
            Some(v) => 0 <= v && v < bound,
            None => true,
        }
}

// Representation only. Predicate values already have type bool. Register
// counts, whether pc can fetch, and which operands are initialized are separate
// questions, so preservation of this predicate alone does not imply progress.
pub open spec fn spec_state_well_formed(s: ThreadState) -> bool {
    &&& spec_opt_seq_bounded(s.h, 65536)
    &&& spec_opt_seq_bounded(s.r, 4294967296)
    &&& spec_opt_seq_bounded(s.rd, 18446744073709551616)
    &&& spec_opt_seq_bounded(s.f, 4294967296)
    &&& spec_mem_well_formed(s.mem)
}

pub open spec fn spec_same_register_shape(a: ThreadState, b: ThreadState) -> bool {
    &&& a.p.len() == b.p.len()
    &&& a.h.len() == b.h.len()
    &&& a.r.len() == b.r.len()
    &&& a.rd.len() == b.rd.len()
    &&& a.f.len() == b.f.len()
}

pub open spec fn spec_state_reg_counts_match(s: ThreadState, prog: &KernelProgram) -> bool {
    &&& s.p.len() == prog.reg_p_count as nat
    &&& s.h.len() == prog.reg_h_count as nat
    &&& s.r.len() == prog.reg_r_count as nat
    &&& s.rd.len() == prog.reg_rd_count as nat
    &&& s.f.len() == prog.reg_f_count as nat
}

// ============================================================================
// 5. Operand Readers & Per-Instruction Evaluation
// ============================================================================
// A conditional guarantee: if evaluation succeeds, its value fits the bank.
// An Err has no value to commit; the bound proves nothing about fault freedom.
pub open spec fn spec_result_int_in_range(res: Result<int, StepFault>, bound: int) -> bool {
    match res {
        Ok(v) => 0 <= v && v < bound,
        Err(_) => true,
    }
}

pub open spec fn spec_read_opt_int(seq: Seq<Option<int>>, id: u32, bank: RegisterBank) -> Result<
    int,
    StepFault,
> {
    if (id as nat) >= seq.len() {
        Err(StepFault::OperandOutOfRange { bank, id })
    } else {
        match seq[id as int] {
            Some(v) => Ok(v),
            None => Err(StepFault::UninitializedRegister { bank, id }),
        }
    }
}

pub open spec fn spec_current_r(s: ThreadState, reg: Reg32) -> Result<int, StepFault> {
    spec_read_opt_int(s.r, reg.id, RegisterBank::R32)
}

pub open spec fn spec_current_rd(s: ThreadState, reg: Reg64) -> Result<int, StepFault> {
    spec_read_opt_int(s.rd, reg.id, RegisterBank::R64)
}

pub open spec fn spec_current_f(s: ThreadState, reg: RegF32) -> Result<int, StepFault> {
    spec_read_opt_int(s.f, reg.id, RegisterBank::F32)
}

pub open spec fn spec_current_p(s: ThreadState, pred: Pred) -> Result<bool, StepFault> {
    if (pred.id as nat) >= s.p.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::Pred, id: pred.id })
    } else {
        match s.p[pred.id as int] {
            Some(bit) => Ok(bit),
            None => Err(StepFault::UninitializedRegister { bank: RegisterBank::Pred, id: pred.id }),
        }
    }
}

pub open spec fn spec_read_u32_operand(op: U32Operand, r: Seq<Option<int>>) -> Result<
    int,
    StepFault,
> {
    match op {
        U32Operand::Reg { reg } => spec_read_opt_int(r, reg.id, RegisterBank::R32),
        U32Operand::Imm { val } => Ok(val as int),
    }
}

pub open spec fn spec_read_f32_operand(op: F32Operand, f: Seq<Option<int>>) -> Result<
    int,
    StepFault,
> {
    match op {
        F32Operand::Reg { reg } => spec_read_opt_int(f, reg.id, RegisterBank::F32),
        F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => Ok(bits as int),
    }
}

pub open spec fn spec_read_special(coords: ThreadCoords, reg: SpecialReg) -> int {
    match reg {
        SpecialReg::TidX => coords.tid_x as int,
        SpecialReg::TidY => coords.tid_y as int,
        SpecialReg::TidZ => coords.tid_z as int,
        SpecialReg::LaneId => coords.lane_id as int,
        SpecialReg::CtaIdX => coords.cta_x as int,
        SpecialReg::CtaIdY => coords.cta_y as int,
        SpecialReg::CtaIdZ => coords.cta_z as int,
        SpecialReg::NCtaIdX => coords.ncta_x as int,
        SpecialReg::NCtaIdY => coords.ncta_y as int,
        SpecialReg::NCtaIdZ => coords.ncta_z as int,
    }
}

pub open spec fn spec_eval_add_u32(s: ThreadState, lhs_r: Reg32, rhs_u32: U32Operand) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_wrap32(a + b)),
        },
    }
}

pub open spec fn spec_eval_sub_u32(s: ThreadState, lhs_r: Reg32, rhs_u32: U32Operand) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_wrap32(a - b)),
        },
    }
}

pub open spec fn spec_eval_mul_lo_u32(s: ThreadState, lhs_r: Reg32, rhs_u32: U32Operand) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_wrap32(a * b)),
        },
    }
}

pub open spec fn spec_eval_xor_b32(s: ThreadState, lhs_r: Reg32, rhs_u32: U32Operand) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_xor_b32(a, b)),
        },
    }
}

pub open spec fn spec_eval_mad_lo_u32(
    s: ThreadState,
    a_r: Reg32,
    b_u32: U32Operand,
    c_r: Reg32,
) -> Result<int, StepFault> {
    match spec_current_r(s, a_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(b_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => match spec_current_r(s, c_r) {
                Err(f) => Err(f),
                Ok(c) => Ok(spec_wrap32(a * b + c)),
            },
        },
    }
}

pub open spec fn spec_eval_min_u32(s: ThreadState, lhs_r: Reg32, rhs_r: Reg32) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_current_r(s, rhs_r) {
            Err(f) => Err(f),
            Ok(b) => Ok(
                if a <= b {
                    a
                } else {
                    b
                },
            ),
        },
    }
}

pub open spec fn spec_eval_shl_b32(s: ThreadState, src_r: Reg32, shift: u32) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, src_r) {
        Err(f) => Err(f),
        Ok(a) => Ok(spec_shl_b32(a, shift)),
    }
}

pub open spec fn spec_eval_shr_u32(s: ThreadState, src_r: Reg32, shift: u32) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, src_r) {
        Err(f) => Err(f),
        Ok(a) => Ok(spec_shr_u32(a, shift)),
    }
}

pub open spec fn spec_eval_and_b32(s: ThreadState, src_r: Reg32, mask: u32) -> Result<
    int,
    StepFault,
> {
    match spec_current_r(s, src_r) {
        Err(f) => Err(f),
        Ok(a) => Ok(spec_and_b32(a, mask)),
    }
}

// Both select forms choose a value, not a control-flow path. Even when pred
// is false, an invalid a faults before b can supply the selected value.
/// Predicate-first fault precedence: `pred` is read before the `a_u32` and `b_u32` operands.
pub open spec fn spec_eval_selp_u32(
    s: ThreadState,
    a_u32: U32Operand,
    b_u32: U32Operand,
    pred: Pred,
) -> Result<int, StepFault> {
    match spec_current_p(s, pred) {
        Err(f) => Err(f),
        Ok(bit) => match spec_read_u32_operand(a_u32, s.r) {
            Err(f) => Err(f),
            Ok(a) => match spec_read_u32_operand(b_u32, s.r) {
                Err(f) => Err(f),
                Ok(b) => Ok(
                    if bit {
                        a
                    } else {
                        b
                    },
                ),
            },
        },
    }
}

/// Predicate-first fault precedence: `pred` is read before the `a_f32` and `b_f` operands.
pub open spec fn spec_eval_selp_f32(
    s: ThreadState,
    a_f32: F32Operand,
    b_f: RegF32,
    pred: Pred,
) -> Result<int, StepFault> {
    match spec_current_p(s, pred) {
        Err(f) => Err(f),
        Ok(bit) => match spec_read_f32_operand(a_f32, s.f) {
            Err(f) => Err(f),
            Ok(a) => match spec_current_f(s, b_f) {
                Err(f) => Err(f),
                Ok(b) => Ok(
                    if bit {
                        a
                    } else {
                        b
                    },
                ),
            },
        },
    }
}

pub open spec fn spec_eval_add_u64(s: ThreadState, lhs_rd: Reg64, rhs_rd: Reg64) -> Result<
    int,
    StepFault,
> {
    match spec_current_rd(s, lhs_rd) {
        Err(f) => Err(f),
        Ok(a) => match spec_current_rd(s, rhs_rd) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_wrap64(a + b)),
        },
    }
}

pub open spec fn spec_eval_add_u64_imm(s: ThreadState, lhs_rd: Reg64, imm64: u64) -> Result<
    int,
    StepFault,
> {
    match spec_current_rd(s, lhs_rd) {
        Err(f) => Err(f),
        Ok(a) => Ok(spec_wrap64(a + imm64 as int)),
    }
}

pub open spec fn spec_eval_or_b64_imm(s: ThreadState, src_rd: Reg64, imm64: u64) -> Result<
    int,
    StepFault,
> {
    match spec_current_rd(s, src_rd) {
        Err(f) => Err(f),
        Ok(a) => Ok(spec_or_low(a, imm64 as int, 64)),
    }
}

// Two unsigned 32-bit operands have product at most (2^32 - 1)^2, so the
// wide result retains the high half discarded by MulLoU32. A later AddU64
// of a base address can still wrap, as in the access sequence in address.rs.
pub open spec fn spec_eval_mul_wide_u32(
    s: ThreadState,
    lhs_r: Reg32,
    rhs_u32: U32Operand,
) -> Result<int, StepFault> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_wrap64(a * b)),
        },
    }
}

pub open spec fn spec_eval_setp_u32(
    s: ThreadState,
    op: CmpOp,
    lhs_r: Reg32,
    rhs_u32: U32Operand,
) -> Result<bool, StepFault> {
    match spec_current_r(s, lhs_r) {
        Err(f) => Err(f),
        Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
            Err(f) => Err(f),
            Ok(b) => Ok(spec_cmp(op, a, b)),
        },
    }
}

// Arithmetic may already have wrapped the base, but the four-byte transfer
// itself cannot straddle 2^64. The last possible start is 2^64 - 4. Starting
// at 2^64 - 1 fails the range check before alignment or initialization matters.
pub open spec fn spec_load_global_f32(s: ThreadState, addr_rd: Reg64) -> Result<int, StepFault> {
    match spec_current_rd(s, addr_rd) {
        Err(f) => Err(f),
        Ok(addr) => if addr < 0 || addr > 18446744073709551616 - 4 {
            Err(StepFault::AddressOutOfRange { addr, width_bytes: 4 })
        } else if addr % 4 != 0 {
            Err(StepFault::MisalignedAccess { addr, align_bytes: 4 })
        } else {
            match spec_first_uninit_byte(s.mem, addr, 4) {
                Some(bad) => Err(StepFault::UninitializedRead { addr: bad }),
                None => Ok(spec_load_u32_le(s.mem, addr)),
            }
        },
    }
}

// A store needs the source word, not the old destination bytes. The four
// insertions produce one new map only on success. Another address register
// naming the same bytes sees the write until another store replaces them.
pub open spec fn spec_store_global_f32(s: ThreadState, addr_rd: Reg64, val_f: RegF32) -> Result<
    ThreadState,
    StepFault,
> {
    match spec_current_rd(s, addr_rd) {
        Err(f) => Err(f),
        Ok(addr) => if addr < 0 || addr > 18446744073709551616 - 4 {
            Err(StepFault::AddressOutOfRange { addr, width_bytes: 4 })
        } else if addr % 4 != 0 {
            Err(StepFault::MisalignedAccess { addr, align_bytes: 4 })
        } else {
            match spec_current_f(s, val_f) {
                Err(f) => Err(f),
                Ok(word) => Ok(ThreadState { mem: spec_store_u32_le(s.mem, addr, word), ..s }),
            }
        },
    }
}

// ============================================================================
// 6. Commit Helpers & Instruction Semantics
// ============================================================================
pub open spec fn spec_set_r(s: ThreadState, id: u32, val: int) -> ThreadState {
    ThreadState { r: s.r.update(id as int, Some(val)), ..s }
}

pub open spec fn spec_set_rd(s: ThreadState, id: u32, val: int) -> ThreadState {
    ThreadState { rd: s.rd.update(id as int, Some(val)), ..s }
}

pub open spec fn spec_set_f(s: ThreadState, id: u32, val: int) -> ThreadState {
    ThreadState { f: s.f.update(id as int, Some(val)), ..s }
}

pub open spec fn spec_set_p(s: ThreadState, id: u32, val: bool) -> ThreadState {
    ThreadState { p: s.p.update(id as int, Some(val)), ..s }
}

// The setters above perform no validation. Each commit helper checks the
// destination before inspecting the pure result computed from the old state.
// Thus an invalid destination wins even over Err, and an in-place add reads
// the old destination as a source before replacing it.
pub open spec fn spec_commit_r(
    s: ThreadState,
    dst: Reg32,
    computed: Result<int, StepFault>,
) -> Result<ThreadState, StepFault> {
    if (dst.id as nat) >= s.r.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::R32, id: dst.id })
    } else {
        match computed {
            Ok(val) => Ok(spec_set_r(s, dst.id, val)),
            Err(f) => Err(f),
        }
    }
}

pub open spec fn spec_commit_rd(
    s: ThreadState,
    dst: Reg64,
    computed: Result<int, StepFault>,
) -> Result<ThreadState, StepFault> {
    if (dst.id as nat) >= s.rd.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::R64, id: dst.id })
    } else {
        match computed {
            Ok(val) => Ok(spec_set_rd(s, dst.id, val)),
            Err(f) => Err(f),
        }
    }
}

pub open spec fn spec_commit_f(
    s: ThreadState,
    dst: RegF32,
    computed: Result<int, StepFault>,
) -> Result<ThreadState, StepFault> {
    if (dst.id as nat) >= s.f.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: dst.id })
    } else {
        match computed {
            Ok(val) => Ok(spec_set_f(s, dst.id, val)),
            Err(f) => Err(f),
        }
    }
}

pub open spec fn spec_commit_p(
    s: ThreadState,
    dst: Pred,
    computed: Result<bool, StepFault>,
) -> Result<ThreadState, StepFault> {
    if (dst.id as nat) >= s.p.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::Pred, id: dst.id })
    } else {
        match computed {
            Ok(val) => Ok(spec_set_p(s, dst.id, val)),
            Err(f) => Err(f),
        }
    }
}

// Transport refers to F32 data flow, not an absence of computation: integer
// address arithmetic and comparisons can still change which word gets copied.
// ideal::transport_lines checks this restriction across the entire flat body.
/// Instructions without floating-point arithmetic, rounding a constant, or narrowing.
pub open spec fn spec_transport_inst(inst: KernelInst) -> bool {
    match inst {
        KernelInst::MovF32 { src_f32: src, .. } | KernelInst::SelpF32 { a_f32: src, .. } => !(
        src is Rounded),
        KernelInst::LoadParamU32 { .. }
        | KernelInst::LoadParamU64 { .. }
        | KernelInst::ReadSpecial { .. }
        | KernelInst::MovU32 { .. }
        | KernelInst::AddU32 { .. }
        | KernelInst::SubU32 { .. }
        | KernelInst::MulLoU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::MinU32 { .. }
        | KernelInst::ShlB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::XorB32 { .. }
        | KernelInst::SelpU32 { .. }
        | KernelInst::CvtU64U32 { .. }
        | KernelInst::AddU64 { .. }
        | KernelInst::AddU64Imm { .. }
        | KernelInst::OrB64Imm { .. }
        | KernelInst::MulWideU32 { .. }
        | KernelInst::SetpU32 { .. }
        | KernelInst::LdGlobalF32 { .. }
        | KernelInst::StGlobalF32 { .. } => true,
        _ => false,
    }
}

/// All register, scalar and memory operations implemented by `spec_exec_inst`.
pub open spec fn spec_supported_inst(inst: KernelInst) -> bool {
    spec_transport_inst(inst) || inst is MovF32 || inst is SelpF32 || scalar::spec_scalar_dst(
        inst,
    ) is Some || inst is LdGlobalBf16ToF32 || inst is StGlobalF32AsBf16
}

/// Executes one supported instruction without changing `pc`. Every unsupported variant
/// returns `Err(StepFault::UnsupportedInstruction)`.
pub open spec fn spec_exec_inst(inst: KernelInst, ctx: ThreadContext, s: ThreadState) -> Result<
    ThreadState,
    StepFault,
> {
    match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            let computed: Result<int, StepFault> = if ctx.params_u32.dom().contains(param_id) {
                Ok(ctx.params_u32[param_id] as int)
            } else {
                Err(StepFault::UnboundParam { param_id })
            };
            spec_commit_r(s, dst_r, computed)
        },
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let computed: Result<int, StepFault> = if ctx.params_u64.dom().contains(param_id) {
                Ok(ctx.params_u64[param_id] as int)
            } else {
                Err(StepFault::UnboundParam { param_id })
            };
            spec_commit_rd(s, dst_rd, computed)
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            spec_commit_r(s, dst_r, Ok(spec_read_special(ctx.coords, reg)))
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            spec_commit_r(s, dst_r, spec_read_u32_operand(src_u32, s.r))
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            spec_commit_f(s, dst_f, spec_read_f32_operand(src_f32, s.f))
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            spec_commit_r(s, dst_r, spec_eval_add_u32(s, lhs_r, rhs_u32))
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => {
            spec_commit_r(s, dst_r, spec_eval_sub_u32(s, lhs_r, rhs_u32))
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => {
            spec_commit_r(s, dst_r, spec_eval_mul_lo_u32(s, lhs_r, rhs_u32))
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            spec_commit_r(s, dst_r, spec_eval_mad_lo_u32(s, a_r, b_u32, c_r))
        },
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => {
            spec_commit_r(s, dst_r, spec_eval_min_u32(s, lhs_r, rhs_r))
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            spec_commit_r(s, dst_r, spec_eval_shl_b32(s, src_r, shift))
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            spec_commit_r(s, dst_r, spec_eval_shr_u32(s, src_r, shift))
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            spec_commit_r(s, dst_r, spec_eval_and_b32(s, src_r, mask))
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            spec_commit_r(s, dst_r, spec_eval_xor_b32(s, lhs_r, rhs_u32))
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            spec_commit_r(s, dst_r, spec_eval_selp_u32(s, a_u32, b_u32, pred))
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            spec_commit_f(s, dst_f, spec_eval_selp_f32(s, a_f32, b_f, pred))
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            spec_commit_rd(s, dst_rd, spec_current_r(s, src_r))
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            spec_commit_rd(s, dst_rd, spec_eval_add_u64(s, lhs_rd, rhs_rd))
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            spec_commit_rd(s, dst_rd, spec_eval_add_u64_imm(s, lhs_rd, imm64))
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            spec_commit_rd(s, dst_rd, spec_eval_or_b64_imm(s, src_rd, imm64))
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            spec_commit_rd(s, dst_rd, spec_eval_mul_wide_u32(s, lhs_r, rhs_u32))
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            spec_commit_p(s, dst_p, spec_eval_setp_u32(s, op, lhs_r, rhs_u32))
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            spec_commit_f(s, dst_f, spec_load_global_f32(s, addr_rd))
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => { spec_store_global_f32(s, addr_rd, val_f) },
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => match bf16::spec_load(
            ctx,
            s,
            dst_f,
            tmp_h,
            addr_rd,
            0,
        ) {
            Ok((t, _)) => Ok(t),
            Err(f) => Err(f),
        },
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => match bf16::spec_store(
            ctx,
            s,
            addr_rd,
            tmp_h,
            val_f,
            0,
        ) {
            Ok((t, _)) => Ok(t),
            Err(f) => Err(f),
        },
        // Resolve against s, not the incremented state. Only an Ok carries the
        // new ordinal out; on Err, spec_step returns the original s unchanged.
        _ => match scalar::spec_scalar_dst(inst) {
            Some(dst) => spec_commit_f(
                ThreadState { scalar_ordinal: s.scalar_ordinal + 1, ..s },
                dst,
                scalar::spec_scalar_word(inst, ctx, s),
            ),
            None => Err(StepFault::UnsupportedInstruction),
        },
    }
}

// ============================================================================
// 7. Flat Control Flow & Concrete Step Relation
// ============================================================================
// A target is an ID, not a PC. Search starts at line zero even for backward
// branches. It stops at the first match, without needing uniqueness as a
// premise; proving the module has unique labels is a separate structural task.
/// First line index carrying `Label { id: target }`, if any.
pub open spec fn spec_find_label(lines: Seq<FlatPtxLine>, target: u32) -> Option<nat> {
    spec_find_label_from(lines, target, 0)
}

pub open spec fn spec_find_label_from(lines: Seq<FlatPtxLine>, target: u32, idx: nat) -> Option<nat>
    decreases lines.len() - idx,
{
    if idx >= lines.len() {
        None
    } else {
        match lines[idx as int] {
            FlatPtxLine::Label { id } => if id == target {
                Some(idx)
            } else {
                spec_find_label_from(lines, target, (idx + 1) as nat)
            },
            _ => spec_find_label_from(lines, target, (idx + 1) as nat),
        }
    }
}

pub open spec fn spec_with_pc(s: ThreadState, pc: nat) -> ThreadState {
    ThreadState { pc, ..s }
}

// A taken branch lands on the label itself. Fetching that label changes no
// data but consumes a Next step. Ret instead stops at its own PC; falling off
// the last line is not an implicit Ret and faults on the next fetch.
/// One concrete step of a single thread executing `lines` under `ctx`.
pub open spec fn spec_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
) -> StepOutcome {
    if s.pc >= lines.len() {
        StepOutcome::Faulted(s, StepFault::PcOutOfBounds)
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Label { .. } => StepOutcome::Next(spec_with_pc(s, s.pc + 1)),
            FlatPtxLine::Inst { inst } => match spec_exec_inst(inst, ctx, s) {
                Ok(t) => StepOutcome::Next(spec_with_pc(t, s.pc + 1)),
                Err(f) => StepOutcome::Faulted(s, f),
            },
            FlatPtxLine::Branch { target_label } => match spec_find_label(lines, target_label) {
                Some(j) => StepOutcome::Next(spec_with_pc(s, j)),
                None => StepOutcome::Faulted(s, StepFault::MissingLabel { target_label }),
            },
            FlatPtxLine::BranchIf { pred, negated, target_label } => {
                // Even fallthrough requires a resolvable label. Once found, the
                // branch is taken exactly when the predicate differs from negated.
                match spec_find_label(lines, target_label) {
                    None => StepOutcome::Faulted(s, StepFault::MissingLabel { target_label }),
                    Some(j) => match spec_current_p(s, pred) {
                        Err(f) => StepOutcome::Faulted(s, f),
                        Ok(bit) => if if negated {
                            !bit
                        } else {
                            bit
                        } {
                            StepOutcome::Next(spec_with_pc(s, j))
                        } else {
                            StepOutcome::Next(spec_with_pc(s, s.pc + 1))
                        },
                    },
                }
            },
            FlatPtxLine::Ret => StepOutcome::Terminated(s),
        }
    }
}

pub open spec fn spec_step_is_next(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    s_next: ThreadState,
) -> bool {
    match spec_step(lines, ctx, s) {
        StepOutcome::Next(t) => spec_state_eq(t, s_next),
        _ => false,
    }
}

pub open spec fn spec_is_next(lines: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState) -> bool {
    match spec_step(lines, ctx, s) {
        StepOutcome::Next(_) => true,
        _ => false,
    }
}

pub open spec fn spec_is_terminated(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
) -> bool {
    match spec_step(lines, ctx, s) {
        StepOutcome::Terminated(_) => true,
        _ => false,
    }
}

pub open spec fn spec_fault_is(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    expected: StepFault,
) -> bool {
    match spec_step(lines, ctx, s) {
        StepOutcome::Faulted(_, f) => spec_fault_eq(f, expected),
        _ => false,
    }
}

// This total projection loses the outcome tag. Its fallback is not a no-op
// transition: use spec_is_next or spec_step_is_next to justify advancing.
/// The successor state if the step is `Next`; otherwise returns `s`.
pub open spec fn spec_next_state(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
) -> ThreadState {
    match spec_step(lines, ctx, s) {
        StepOutcome::Next(t) => t,
        _ => s,
    }
}

// ============================================================================
// 8. Finite Trace Relation
// ============================================================================
// n is not a timeout. At zero the next fetch must already stop; at positive
// n an early stop invalidates the proposed length. Thus an immediate fault and
// an immediate return both have length zero but different outcome tags.
/// Reaches a terminal or fault outcome after exactly `n` successful `Next` steps followed
/// by one final step that is not `Next`.
pub open spec fn spec_trace_ends(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    outcome: StepOutcome,
) -> bool
    decreases n,
{
    if n == 0 {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(_) => false,
            o => spec_outcome_eq(o, outcome),
        }
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(s1) => spec_trace_ends(lines, ctx, s1, (n - 1) as nat, outcome),
            _ => false,
        }
    }
}

// ============================================================================
// 8b. Declarative Global Memory Event Trace
// ============================================================================
// Distinguish the zero-based position in the event list from step_index and
// pc. A branch to a label at line 8 followed by a load at line 9 can make
// event 0 occur at step 2, PC 9. None of these steps consumes a scalar choice.
/// One committed global memory access observed by the concrete operational step relation.
/// `step_index` counts successful steps, not accesses. `addr` is a byte address; `bytes`
/// lists the `width` transferred bytes in increasing address order.
pub ghost struct MemoryEvent {
    pub step_index: nat,
    pub pc: nat,
    pub is_write: bool,
    pub addr: int,
    pub width: nat,
    pub bytes: Seq<int>,
}

/// Little-endian byte decomposition of a 32-bit F32 raw bit pattern.
pub open spec fn spec_u32_le_bytes(word: int) -> Seq<int> {
    seq![word % 256, (word / 256) % 256, (word / 65536) % 256, (word / 16777216) % 256]
}

/// Little-endian bytes present at `addr` in the pre-state byte map.
pub open spec fn spec_mem_bytes_le(mem: Map<int, int>, addr: int) -> Seq<int> {
    seq![mem[addr] % 256, mem[addr + 1] % 256, mem[addr + 2] % 256, mem[addr + 3] % 256]
}

/// Register, direction and exact byte span. Fetch does not depend on address
/// evaluation, register contents, alignment, initialization or commit.
pub open spec fn spec_fetched_access(line: FlatPtxLine) -> Option<(Reg64, bool, nat)> {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { addr_rd, .. } } => Some(
            (addr_rd, false, 4),
        ),
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, .. } } => Some(
            (addr_rd, true, 4),
        ),
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { addr_rd, .. } } => Some(
            (addr_rd, false, 2),
        ),
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, .. } } => Some(
            (addr_rd, true, 2),
        ),
        _ => None,
    }
}

/// Only the requested bytes participate, even for a load at the address limit.
pub open spec fn spec_access_bytes(mem: Map<int, int>, addr: int, width: nat) -> Seq<int>
    recommends
        width == 2 || width == 4,
{
    if width == 2 {
        seq![mem[addr] % 256, mem[addr + 1] % 256]
    } else {
        spec_mem_bytes_le(mem, addr)
    }
}

// The caller supplies a step number here, not evidence that the state is
// reachable then. The collector supplies consecutive numbers; the provenance
// proof connects each recorded number back to its reached pre-state.
/// Only the fetched instruction of a successful step can commit an access. Branches
/// select which PCs are reached via `spec_step`; neither a skipped arm nor a failing
/// instruction contributes an event. Operand reads use the state before the commit.
pub open spec fn spec_step_mem_event(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
) -> Option<MemoryEvent> {
    if s.pc >= lines.len() || !spec_is_next(lines, ctx, s) {
        None
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalF32 { addr_rd, .. },
            } => match spec_current_rd(s, addr_rd) {
                Ok(addr) => Some(
                    MemoryEvent {
                        step_index,
                        pc: s.pc,
                        is_write: false,
                        addr,
                        width: 4,
                        bytes: spec_mem_bytes_le(s.mem, addr),
                    },
                ),
                Err(_) => None,
            },
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } } => match (
                spec_current_rd(s, addr_rd),
                spec_current_f(s, val_f),
            ) {
                (Ok(addr), Ok(word)) => Some(
                    MemoryEvent {
                        step_index,
                        pc: s.pc,
                        is_write: true,
                        addr,
                        width: 4,
                        bytes: spec_u32_le_bytes(word),
                    },
                ),
                _ => None,
            },
            FlatPtxLine::Inst {
                inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd },
            } => match bf16::spec_load(ctx, s, dst_f, tmp_h, addr_rd, step_index) {
                Ok((_, e)) => Some(e),
                Err(_) => None,
            },
            FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f },
            } => match bf16::spec_store(ctx, s, addr_rd, tmp_h, val_f, step_index) {
                Ok((_, e)) => Some(e),
                Err(_) => None,
            },
            _ => None,
        }
    }
}

/// Candidate endpoint only: `spec_trace_ends` must still establish the exact length
/// and that the last step did not succeed with `Next`.
pub open spec fn spec_trace_outcome(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
) -> StepOutcome {
    spec_step(lines, ctx, spec_trace_state_after(lines, ctx, s, n))
}

/// Collect at most `n` steps. `step_base` advances on every `Next`, even when the
/// event list gains no element. An early stop yields an empty suffix, so the
/// collector alone cannot certify a run length or distinguish a fault from `Ret`.
pub open spec fn spec_collect_trace_events_from(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_base: nat,
    n: nat,
) -> Seq<MemoryEvent>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(s1) => {
                let rest = spec_collect_trace_events_from(
                    lines,
                    ctx,
                    s1,
                    step_base + 1,
                    (n - 1) as nat,
                );
                match spec_step_mem_event(lines, ctx, s, step_base) {
                    Some(e) => seq![e] + rest,
                    None => rest,
                }
            },
            _ => Seq::empty(),
        }
    }
}

pub open spec fn spec_collect_trace_events(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
) -> Seq<MemoryEvent> {
    spec_collect_trace_events_from(lines, ctx, s0, 0, n)
}

/// Pure declarative trace relation: `events` is exactly the ordered sequence of committed
/// global memory events for a finite run of `n` successful `Next` steps followed by one
/// non-`Next` step. It binds directly to `spec_trace_ends` and compares against the
/// step-recursive collector, so a caller cannot supply events as facts.
pub open spec fn spec_trace_events(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
) -> bool {
    &&& spec_trace_ends(lines, ctx, s0, n, spec_trace_outcome(lines, ctx, s0, n))
    &&& events == spec_collect_trace_events(lines, ctx, s0, n)
}

// If asked for more steps than exist, recursion stops at the first non-Next
// state. Consequently spec_trace_outcome can repeat an endpoint at a larger
// index, while spec_trace_ends accepts only its actual length.
/// State reached after `steps` successful `Next` steps from `s0` when those steps exist.
pub open spec fn spec_trace_state_after(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    steps: nat,
) -> ThreadState
    decreases steps,
{
    if steps == 0 {
        s0
    } else {
        match spec_step(lines, ctx, s0) {
            StepOutcome::Next(s1) => spec_trace_state_after(lines, ctx, s1, (steps - 1) as nat),
            _ => s0,
        }
    }
}

// Check each list position i by replaying from this suffix's starting state.
// The event carries an absolute step number, so subtract step_base to obtain
// the local replay length. Strict order rules out duplicates, not omissions;
// lemma_trace_events_complete supplies the converse for committed accesses.
/// Event indices are strictly increasing within the successful prefix. Each event
/// identifies the instruction fetched in the state actually reached at that step.
pub open spec fn spec_trace_events_have_provenance(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_base: nat,
    n: nat,
    events: Seq<MemoryEvent>,
) -> bool {
    forall|i: int|
        0 <= i < events.len() ==> {
            let e = #[trigger] events[i];
            let pre = spec_trace_state_after(lines, ctx, s, (e.step_index - step_base) as nat);
            &&& step_base <= e.step_index < step_base + n
            &&& spec_step_mem_event(lines, ctx, pre, e.step_index) == Some(e)
            &&& forall|j: int|
                i < j < events.len() ==> e.step_index < #[trigger] events[j].step_index
        }
}

// ============================================================================
// 9. Sound Step Lemmas
// ============================================================================
// The relations compare a proposed state or outcome to a computed one. To
// compare two proposals, reverse the first comparison and compose through the
// computed value. The fault cases retain payloads such as the missing byte.
proof fn lemma_state_eq_refl(a: ThreadState)
    ensures
        spec_state_eq(a, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    assert(a.mem =~= a.mem);
    assert(a.r =~= a.r);
    assert(a.rd =~= a.rd);
    assert(a.f =~= a.f);
    assert(a.p =~= a.p);
    assert(a.h =~= a.h);
}

proof fn lemma_state_eq_sym(a: ThreadState, b: ThreadState)
    requires
        spec_state_eq(a, b),
    ensures
        spec_state_eq(b, a),
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    assert(a.mem =~= b.mem);
    assert(b.mem =~= a.mem);
    assert(a.r =~= b.r);
    assert(b.r =~= a.r);
    assert(a.rd =~= b.rd);
    assert(b.rd =~= a.rd);
    assert(a.f =~= b.f);
    assert(b.f =~= a.f);
    assert(a.p =~= b.p);
    assert(b.p =~= a.p);
    assert(a.h =~= b.h);
    assert(b.h =~= a.h);
}

proof fn lemma_state_eq_trans(a: ThreadState, b: ThreadState, c: ThreadState)
    requires
        spec_state_eq(a, b),
        spec_state_eq(b, c),
    ensures
        spec_state_eq(a, c),
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    assert(a.mem =~= c.mem);
    assert(a.r =~= c.r);
    assert(a.rd =~= c.rd);
    assert(a.f =~= c.f);
    assert(a.p =~= c.p);
    assert(a.h =~= c.h);
}

proof fn lemma_fault_eq_refl(a: StepFault)
    ensures
        spec_fault_eq(a, a),
{
    match a {
        StepFault::PcOutOfBounds => {},
        StepFault::MissingLabel { .. } => {},
        StepFault::OperandOutOfRange { .. } => {},
        StepFault::UninitializedRegister { .. } => {},
        StepFault::UnboundParam { .. } => {},
        StepFault::UnsupportedInstruction => {},
        StepFault::ExceptionalScalar | StepFault::UnsupportedScalar => {},
        StepFault::MisalignedAccess { .. } => {},
        StepFault::AddressOutOfRange { .. } => {},
        StepFault::UninitializedRead { .. } => {},
    }
}

proof fn lemma_fault_eq_sym(a: StepFault, b: StepFault)
    requires
        spec_fault_eq(a, b),
    ensures
        spec_fault_eq(b, a),
{
    match a {
        StepFault::PcOutOfBounds => {
            assert(b == StepFault::PcOutOfBounds);
        },
        StepFault::MissingLabel { .. } => {},
        StepFault::OperandOutOfRange { .. } => {},
        StepFault::UninitializedRegister { .. } => {},
        StepFault::UnboundParam { .. } => {},
        StepFault::UnsupportedInstruction => {},
        StepFault::ExceptionalScalar | StepFault::UnsupportedScalar => {},
        StepFault::MisalignedAccess { .. } => {},
        StepFault::AddressOutOfRange { .. } => {},
        StepFault::UninitializedRead { .. } => {},
    }
}

proof fn lemma_fault_eq_trans(a: StepFault, b: StepFault, c: StepFault)
    requires
        spec_fault_eq(a, b),
        spec_fault_eq(b, c),
    ensures
        spec_fault_eq(a, c),
{
    match a {
        StepFault::PcOutOfBounds => {
            assert(b == StepFault::PcOutOfBounds);
        },
        StepFault::MissingLabel { .. } => {},
        StepFault::OperandOutOfRange { .. } => {},
        StepFault::UninitializedRegister { .. } => {},
        StepFault::UnboundParam { .. } => {},
        StepFault::UnsupportedInstruction => {},
        StepFault::ExceptionalScalar | StepFault::UnsupportedScalar => {},
        StepFault::MisalignedAccess { .. } => {},
        StepFault::AddressOutOfRange { .. } => {},
        StepFault::UninitializedRead { .. } => {},
    }
}

proof fn lemma_outcome_eq_refl(o: StepOutcome)
    ensures
        spec_outcome_eq(o, o),
{
    match o {
        StepOutcome::Next(s) => lemma_state_eq_refl(s),
        StepOutcome::Terminated(s) => lemma_state_eq_refl(s),
        StepOutcome::Faulted(s, f) => {
            lemma_state_eq_refl(s);
            lemma_fault_eq_refl(f);
        },
    }
}

proof fn lemma_outcome_eq_sym(a: StepOutcome, b: StepOutcome)
    requires
        spec_outcome_eq(a, b),
    ensures
        spec_outcome_eq(b, a),
{
    match a {
        StepOutcome::Next(sa) => match b {
            StepOutcome::Next(sb) => lemma_state_eq_sym(sa, sb),
            _ => {},
        },
        StepOutcome::Terminated(sa) => match b {
            StepOutcome::Terminated(sb) => lemma_state_eq_sym(sa, sb),
            _ => {},
        },
        StepOutcome::Faulted(sa, fa) => match b {
            StepOutcome::Faulted(sb, fb) => {
                lemma_state_eq_sym(sa, sb);
                lemma_fault_eq_sym(fa, fb);
            },
            _ => {},
        },
    }
}

proof fn lemma_outcome_eq_trans(a: StepOutcome, b: StepOutcome, c: StepOutcome)
    requires
        spec_outcome_eq(a, b),
        spec_outcome_eq(b, c),
    ensures
        spec_outcome_eq(a, c),
{
    match a {
        StepOutcome::Next(sa) => match b {
            StepOutcome::Next(sb) => match c {
                StepOutcome::Next(sc) => lemma_state_eq_trans(sa, sb, sc),
                _ => {},
            },
            _ => {},
        },
        StepOutcome::Terminated(sa) => match b {
            StepOutcome::Terminated(sb) => match c {
                StepOutcome::Terminated(sc) => lemma_state_eq_trans(sa, sb, sc),
                _ => {},
            },
            _ => {},
        },
        StepOutcome::Faulted(sa, fa) => match b {
            StepOutcome::Faulted(sb, fb) => match c {
                StepOutcome::Faulted(sc, fc) => {
                    lemma_state_eq_trans(sa, sb, sc);
                    lemma_fault_eq_trans(fa, fb, fc);
                },
                _ => {},
            },
            _ => {},
        },
    }
}

/// The step relation has at most one `Next` successor for a given `(lines, ctx, s)`.
pub proof fn lemma_step_next_state_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    s1: ThreadState,
    s2: ThreadState,
)
    requires
        spec_step_is_next(lines, ctx, s, s1),
        spec_step_is_next(lines, ctx, s, s2),
    ensures
        spec_state_eq(s1, s2),
{
    let o = spec_step(lines, ctx, s);
    match o {
        StepOutcome::Next(t) => {
            assert(spec_state_eq(t, s1));
            assert(spec_state_eq(t, s2));
            lemma_state_eq_sym(t, s1);
            lemma_state_eq_trans(s1, t, s2);
        },
        _ => {},
    }
}

// Fixing ctx fixes the entire request stream. Both witnesses must follow
// the same computed successor at each positive length. This does not supply
// an endpoint or compare endpoints under different streams.
/// A trace of a fixed length has at most one terminal or fault outcome.
pub proof fn lemma_trace_ends_deterministic(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    o1: StepOutcome,
    o2: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s0, n, o1),
        spec_trace_ends(lines, ctx, s0, n, o2),
    ensures
        spec_outcome_eq(o1, o2),
    decreases n,
{
    if n == 0 {
        let o = spec_step(lines, ctx, s0);
        match o {
            StepOutcome::Next(_) => {},
            _ => {
                assert(spec_outcome_eq(o, o1));
                assert(spec_outcome_eq(o, o2));
                lemma_outcome_eq_sym(o, o1);
                lemma_outcome_eq_trans(o1, o, o2);
            },
        }
    } else {
        let o = spec_step(lines, ctx, s0);
        match o {
            StepOutcome::Next(s1) => {
                lemma_trace_ends_deterministic(lines, ctx, s1, (n - 1) as nat, o1, o2);
            },
            _ => {},
        }
    }
}

/// Every finite trace outcome is either `Terminated` or `Faulted`, never `Next`.
pub proof fn lemma_trace_ends_is_terminal_or_fault(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s0, n, outcome),
    ensures
        match outcome {
            StepOutcome::Next(_) => false,
            _ => true,
        },
    decreases n,
{
    if n == 0 {
        let o = spec_step(lines, ctx, s0);
        match o {
            StepOutcome::Next(_) => {},
            StepOutcome::Terminated(_) => {
                match outcome {
                    StepOutcome::Terminated(_) => {},
                    _ => {},
                }
            },
            StepOutcome::Faulted(_, _) => {
                match outcome {
                    StepOutcome::Faulted(_, _) => {},
                    _ => {},
                }
            },
        }
    } else {
        let o = spec_step(lines, ctx, s0);
        match o {
            StepOutcome::Next(s1) => {
                lemma_trace_ends_is_terminal_or_fault(lines, ctx, s1, (n - 1) as nat, outcome);
            },
            _ => {},
        }
    }
}

/// If a fixed-length trace ends in `outcome`, it also ends in the deterministic outcome
/// selected by `spec_trace_outcome`.
pub proof fn lemma_trace_ends_with_outcome_fn(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s, n, outcome),
    ensures
        spec_trace_ends(lines, ctx, s, n, spec_trace_outcome(lines, ctx, s, n)),
    decreases n,
{
    if n == 0 {
        let o = spec_step(lines, ctx, s);
        match o {
            StepOutcome::Next(_) => {},
            _ => {
                lemma_outcome_eq_refl(o);
            },
        }
    } else {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(s1) => {
                lemma_trace_ends_with_outcome_fn(lines, ctx, s1, (n - 1) as nat, outcome);
            },
            _ => {},
        }
    }
}

/// Every finite trace accepted by `spec_trace_ends` determines exactly one event sequence
/// via `spec_collect_trace_events`, which satisfies `spec_trace_events`; any other sequence
/// satisfying `spec_trace_events` for the same inputs is equal to it.
pub proof fn lemma_trace_ends_events_adequate_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s0, n, outcome),
    ensures
        spec_trace_events(lines, ctx, s0, n, spec_collect_trace_events(lines, ctx, s0, n)),
        forall|events: Seq<MemoryEvent>|
            spec_trace_events(lines, ctx, s0, n, events) ==> events == spec_collect_trace_events(
                lines,
                ctx,
                s0,
                n,
            ),
        spec_outcome_eq(spec_trace_outcome(lines, ctx, s0, n), outcome),
{
    // First show spec_trace_outcome passes the exact-length test.
    // Sequence uniqueness then follows from equality to the same collector;
    // determinacy ties that endpoint to the supplied outcome, even for faults.
    lemma_trace_ends_with_outcome_fn(lines, ctx, s0, n, outcome);
    lemma_trace_ends_deterministic(
        lines,
        ctx,
        s0,
        n,
        spec_trace_outcome(lines, ctx, s0, n),
        outcome,
    );
}

/// A run cannot reach a non-Next outcome at two different lengths.
proof fn lemma_trace_length_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    m: nat,
    a: StepOutcome,
    b: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s, n, a),
        spec_trace_ends(lines, ctx, s, m, b),
    ensures
        n == m,
    decreases n,
{
    // If exactly one count were zero the same fetch would have to stop and
    // advance. Otherwise strip a shared Next until both counts reach zero.
    if n > 0 && m > 0 {
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => lemma_trace_length_unique(
                lines,
                ctx,
                t,
                (n - 1) as nat,
                (m - 1) as nat,
                a,
                b,
            ),
            _ => {},
        }
    }
}

/// Determinacy does not depend on a caller choosing the same trace length.
pub proof fn lemma_trace_events_unique(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    m: nat,
    events1: Seq<MemoryEvent>,
    events2: Seq<MemoryEvent>,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events1),
        spec_trace_events(lines, ctx, s0, m, events2),
    ensures
        n == m,
        events1 == events2,
{
    lemma_trace_length_unique(
        lines,
        ctx,
        s0,
        n,
        m,
        spec_trace_outcome(lines, ctx, s0, n),
        spec_trace_outcome(lines, ctx, s0, m),
    );
}

/// A trace-event relation witness always ends in a finite terminal or fault outcome.
pub proof fn lemma_trace_events_implies_trace_ends(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events),
    ensures
        spec_trace_ends(lines, ctx, s0, n, spec_trace_outcome(lines, ctx, s0, n)),
{
}

/// A lookup returning `Some(idx)` points to an actual `Label` line with the requested id.
pub proof fn lemma_find_label_from_sound(lines: Seq<FlatPtxLine>, target: u32, idx: nat, found: nat)
    requires
        spec_find_label_from(lines, target, idx) == Some(found),
    ensures
        idx <= found < lines.len(),
        lines[found as int] == (FlatPtxLine::Label { id: target }),
    decreases lines.len() - idx,
{
    if idx >= lines.len() {
    } else {
        match lines[idx as int] {
            FlatPtxLine::Label { id } => {
                if id == target {
                    assert(found == idx);
                } else {
                    lemma_find_label_from_sound(lines, target, (idx + 1) as nat, found);
                }
            },
            _ => {
                lemma_find_label_from_sound(lines, target, (idx + 1) as nat, found);
            },
        }
    }
}

pub proof fn lemma_find_label_sound(lines: Seq<FlatPtxLine>, target: u32, found: nat)
    requires
        spec_find_label(lines, target) == Some(found),
    ensures
        found < lines.len(),
        lines[found as int] == (FlatPtxLine::Label { id: target }),
{
    lemma_find_label_from_sound(lines, target, 0, found);
}

/// Completeness: if the sequence contains a label with id `target`, lookup finds one.
pub proof fn lemma_find_label_from_complete(
    lines: Seq<FlatPtxLine>,
    target: u32,
    idx: nat,
    present: nat,
)
    requires
        idx <= present < lines.len(),
        lines[present as int] == (FlatPtxLine::Label { id: target }),
    ensures
        spec_find_label_from(lines, target, idx) is Some,
    decreases lines.len() - idx,
{
    if idx >= lines.len() {
    } else {
        if idx == present {
            assert(lines[idx as int] == (FlatPtxLine::Label { id: target }));
        } else {
            match lines[idx as int] {
                FlatPtxLine::Label { id } => {
                    if id == target {
                    } else {
                        lemma_find_label_from_complete(lines, target, (idx + 1) as nat, present);
                    }
                },
                _ => {
                    lemma_find_label_from_complete(lines, target, (idx + 1) as nat, present);
                },
            }
        }
    }
}

// machine::spec_branches_well_scoped supplies a witness for each branch.
// The chosen j need not be the first match: any witness in the unsearched
// suffix suffices for completeness. Soundness separately bounds the actual PC.
/// Any branch line in a well-scoped sequence has a resolving label lookup.
pub proof fn lemma_branch_target_resolves(lines: Seq<FlatPtxLine>, i: int, target: u32)
    requires
        spec_branches_well_scoped(lines),
        0 <= i < lines.len(),
        match lines[i] {
            FlatPtxLine::Branch { target_label } => target_label == target,
            FlatPtxLine::BranchIf { target_label, .. } => target_label == target,
            _ => false,
        },
    ensures
        spec_find_label(lines, target) is Some,
{
    match lines[i] {
        FlatPtxLine::Branch { target_label } => {
            assert(exists|j: int|
                0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                    id: target_label,
                }));
            let j = choose|j: int|
                0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                    id: target_label,
                });
            lemma_find_label_from_complete(lines, target_label, 0, j as nat);
        },
        FlatPtxLine::BranchIf { target_label, .. } => {
            assert(exists|j: int|
                0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                    id: target_label,
                }));
            let j = choose|j: int|
                0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                    id: target_label,
                });
            lemma_find_label_from_complete(lines, target_label, 0, j as nat);
        },
        _ => {},
    }
}

/// `spec_first_uninit_byte` returns `None` exactly when all requested bytes are initialized.
pub proof fn lemma_first_uninit_byte_none_iff_initialized(mem: Map<int, int>, addr: int, width: nat)
    ensures
        (spec_first_uninit_byte(mem, addr, width) is None) <==> spec_bytes_initialized(
            mem,
            addr,
            width,
        ),
    decreases width,
{
    if width == 0 {
    } else if !mem.dom().contains(addr) {
        assert(spec_first_uninit_byte(mem, addr, width) == Some(addr));
    } else {
        lemma_first_uninit_byte_none_iff_initialized(mem, addr + 1, (width - 1) as nat);
    }
}

/// Initial thread state is well formed whenever the initial byte map is well formed.
pub proof fn lemma_initial_state_well_formed(prog: &KernelProgram, mem: Map<int, int>)
    requires
        spec_mem_well_formed(mem),
    ensures
        spec_state_well_formed(spec_initial_state_for_program(prog, mem)),
        spec_state_reg_counts_match(spec_initial_state_for_program(prog, mem), prog),
{
    broadcast use vstd::seq::group_seq_lemmas;

    let s = spec_initial_state_for_program(prog, mem);
    assert(s.h.len() == prog.reg_h_count as nat);
    assert(s.r.len() == prog.reg_r_count as nat);
    assert(s.rd.len() == prog.reg_rd_count as nat);
    assert(s.f.len() == prog.reg_f_count as nat);
    assert forall|i: int| 0 <= i < s.h.len() implies match #[trigger] s.h[i] {
        Some(v) => 0 <= v && v < 65536,
        None => true,
    } by {
        assert(s.h[i] is None);
    }
    assert forall|i: int| 0 <= i < s.r.len() implies match #[trigger] s.r[i] {
        Some(v) => 0 <= v && v < 4294967296,
        None => true,
    } by {
        assert(s.r[i] is None);
    }
    assert forall|i: int| 0 <= i < s.rd.len() implies match #[trigger] s.rd[i] {
        Some(v) => 0 <= v && v < 18446744073709551616,
        None => true,
    } by {
        assert(s.rd[i] is None);
    }
    assert forall|i: int| 0 <= i < s.f.len() implies match #[trigger] s.f[i] {
        Some(v) => 0 <= v && v < 4294967296,
        None => true,
    } by {
        assert(s.f[i] is None);
    }
}

// ============================================================================
// 10. Arithmetic Bound Lemmas
// ============================================================================
// These lemmas justify the representation invariant, not absence of overflow.
// For wrapped results the outer modulus alone gives the bound. For a value
// selected unchanged (e.g. MinU32) the proof needs bounds on the inputs.
proof fn lemma_wrap32_bounded(x: int)
    ensures
        0 <= spec_wrap32(x) && spec_wrap32(x) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(x, 4294967296);
}

proof fn lemma_wrap64_bounded(x: int)
    ensures
        0 <= spec_wrap64(x) && spec_wrap64(x) < 18446744073709551616,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(x, 18446744073709551616);
}

proof fn lemma_shl_b32_bounded(a: int, shift: u32)
    ensures
        0 <= spec_shl_b32(a, shift) && spec_shl_b32(a, shift) < 4294967296,
{
    if shift >= 32 {
    } else {
        vstd::arithmetic::div_mod::lemma_mod_bound(spec_shl_iter(a, shift as nat), 4294967296);
    }
}

proof fn lemma_shr_u32_bounded(a: int, shift: u32)
    ensures
        0 <= spec_shr_u32(a, shift) && spec_shr_u32(a, shift) < 4294967296,
{
    if shift >= 32 {
    } else {
        vstd::arithmetic::div_mod::lemma_mod_bound(spec_shr_iter(a, shift as nat), 4294967296);
    }
}

proof fn lemma_and_b32_bounded(a: int, mask: u32)
    ensures
        0 <= spec_and_b32(a, mask) && spec_and_b32(a, mask) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(spec_and_low(a, mask as int, 32), 4294967296);
}

proof fn lemma_xor_b32_bounded(a: int, b: int)
    ensures
        0 <= spec_xor_b32(a, b) && spec_xor_b32(a, b) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(spec_xor_low(a, b, 32), 4294967296);
}

// Use a wider bound so 2^64 itself is representable. Dropping the low pair
// leaves two words that fit in one fewer bit, even when bit 63 was set.
proof fn lemma_or_low(a: u64, b: u64, bits: u32)
    requires
        bits <= 64,
        a < (1u128 << bits),
        b < (1u128 << bits),
    ensures
        (a | b) == spec_or_low(a as int, b as int, bits as nat),
    decreases bits,
{
    if bits == 0 {
        assert(1u128 << 0 == 1) by (bit_vector);
        assert((0u64 | 0u64) == 0) by (bit_vector);
    } else {
        let hi_a = (a / 2) as u64;
        let hi_b = (b / 2) as u64;
        let rest = (bits - 1) as u32;
        assert(hi_a < (1u128 << rest) && hi_b < (1u128 << rest)) by (bit_vector)
            requires
                1 <= bits <= 64,
                rest == bits - 1,
                a < (1u128 << bits),
                b < (1u128 << bits),
                hi_a == a / 2,
                hi_b == b / 2,
        ;
        lemma_or_low(hi_a, hi_b, rest);
        assert((a | b) / 2 == (hi_a | hi_b)) by (bit_vector)
            requires
                hi_a == a / 2,
                hi_b == b / 2,
        ;
        assert(((a | b) % 2 == 1) == (a % 2 == 1 || b % 2 == 1)) by (bit_vector);
    }
}

proof fn lemma_or_b64(a: u64, b: u64)
    ensures
        (a | b) == spec_or_low(a as int, b as int, 64),
{
    assert(1u128 << 64 == 18446744073709551616) by (bit_vector);
    lemma_or_low(a, b, 64);
}

/// Relate native OR to the complete register update. The source names a
/// pre-state value, including when the destination is the same register.
pub proof fn lemma_exec_or_b64_imm(
    ctx: ThreadContext,
    s: ThreadState,
    dst_rd: Reg64,
    src_rd: Reg64,
    x: u64,
    imm64: u64,
)
    requires
        dst_rd.id < s.rd.len(),
        src_rd.id < s.rd.len(),
        s.rd[src_rd.id as int] == Some(x as int),
    ensures
        spec_exec_inst(KernelInst::OrB64Imm { dst_rd, src_rd, imm64 }, ctx, s) == Ok(
            spec_set_rd(s, dst_rd.id, (x | imm64) as int),
        ),
{
    lemma_or_b64(x, imm64);
}

proof fn lemma_min_u32_bounded(a: int, b: int)
    requires
        0 <= a < 4294967296,
        0 <= b < 4294967296,
    ensures
        0 <= (if a <= b {
            a
        } else {
            b
        }) < 4294967296,
{
}

proof fn lemma_load_u32_le_bounded(mem: Map<int, int>, addr: int)
    ensures
        0 <= spec_load_u32_le(mem, addr) && spec_load_u32_le(mem, addr) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(
        mem[addr] % 256 + (mem[addr + 1] % 256) * 256 + (mem[addr + 2] % 256) * 65536 + (mem[addr
            + 3] % 256) * 16777216,
        4294967296,
    );
}

proof fn lemma_read_special_bounded(coords: ThreadCoords, reg: SpecialReg)
    ensures
        0 <= spec_read_special(coords, reg) && spec_read_special(coords, reg) < 4294967296,
{
    match reg {
        SpecialReg::TidX => {},
        SpecialReg::TidY => {},
        SpecialReg::TidZ => {},
        SpecialReg::LaneId => {},
        SpecialReg::CtaIdX => {},
        SpecialReg::CtaIdY => {},
        SpecialReg::CtaIdZ => {},
        SpecialReg::NCtaIdX => {},
        SpecialReg::NCtaIdY => {},
        SpecialReg::NCtaIdZ => {},
    }
}

// ============================================================================
// 11. Shape Preservation & Operand Bound Lemmas
// ============================================================================
proof fn lemma_read_opt_int_bounded(seq: Seq<Option<int>>, id: u32, bank: RegisterBank, bound: int)
    requires
        spec_opt_seq_bounded(seq, bound),
    ensures
        spec_result_int_in_range(spec_read_opt_int(seq, id, bank), bound),
{
    if (id as nat) < seq.len() {
        match seq[id as int] {
            Some(v) => {},
            None => {},
        }
    }
}

proof fn lemma_read_u32_operand_bounded(op: U32Operand, r: Seq<Option<int>>)
    requires
        spec_opt_seq_bounded(r, 4294967296),
    ensures
        spec_result_int_in_range(spec_read_u32_operand(op, r), 4294967296),
{
    match op {
        U32Operand::Reg { reg } => {
            lemma_read_opt_int_bounded(r, reg.id, RegisterBank::R32, 4294967296);
        },
        U32Operand::Imm { val } => {
            assert(0 <= val as int && (val as int) < 4294967296);
        },
    }
}

proof fn lemma_read_f32_operand_bounded(op: F32Operand, f: Seq<Option<int>>)
    requires
        spec_opt_seq_bounded(f, 4294967296),
    ensures
        spec_result_int_in_range(spec_read_f32_operand(op, f), 4294967296),
{
    match op {
        F32Operand::Reg { reg } => {
            lemma_read_opt_int_bounded(f, reg.id, RegisterBank::F32, 4294967296);
        },
        F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => {
            assert(0 <= bits as int && (bits as int) < 4294967296);
        },
    }
}

proof fn lemma_current_r_bounded(s: ThreadState, reg: Reg32)
    requires
        spec_state_well_formed(s),
    ensures
        spec_result_int_in_range(spec_current_r(s, reg), 4294967296),
{
    lemma_read_opt_int_bounded(s.r, reg.id, RegisterBank::R32, 4294967296);
}

proof fn lemma_current_rd_bounded(s: ThreadState, reg: Reg64)
    requires
        spec_state_well_formed(s),
    ensures
        spec_result_int_in_range(spec_current_rd(s, reg), 18446744073709551616),
{
    lemma_read_opt_int_bounded(s.rd, reg.id, RegisterBank::R64, 18446744073709551616);
}

proof fn lemma_current_f_bounded(s: ThreadState, reg: RegF32)
    requires
        spec_state_well_formed(s),
    ensures
        spec_result_int_in_range(spec_current_f(s, reg), 4294967296),
{
    lemma_read_opt_int_bounded(s.f, reg.id, RegisterBank::F32, 4294967296);
}

// Prove the new invariant at an arbitrary lookup in the updated sequence.
// At idx use the computed value's bound; everywhere else rewrite to seq[i]
// so the old invariant applies. No other slot must be initialized.
proof fn lemma_opt_seq_bounded_update(seq: Seq<Option<int>>, idx: int, val: int, bound: int)
    requires
        spec_opt_seq_bounded(seq, bound),
        0 <= idx < seq.len(),
        0 <= val < bound,
    ensures
        spec_opt_seq_bounded(seq.update(idx, Some(val)), bound),
{
    broadcast use vstd::seq::group_seq_lemmas;

    assert(seq.update(idx, Some(val)).len() == seq.len());
    assert(seq.update(idx, Some(val))[idx] == Some(val));
    assert forall|i: int|
        0 <= i < seq.update(idx, Some(val)).len() implies match #[trigger] seq.update(
        idx,
        Some(val),
    )[i] {
        Some(v) => 0 <= v && v < bound,
        None => true,
    } by {
        if i == idx {
            assert(seq.update(idx, Some(val))[i] == Some(val));
        } else {
            assert(seq.update(idx, Some(val))[i] == seq[i]);
        }
    }
}

proof fn lemma_commit_r_preserves_shape(
    s: ThreadState,
    dst: Reg32,
    computed: Result<int, StepFault>,
)
    requires
        spec_state_well_formed(s),
        spec_result_int_in_range(computed, 4294967296),
    ensures
        match spec_commit_r(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.r.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_r(s, dst.id, v);
                lemma_opt_seq_bounded_update(s.r, dst.id as int, v, 4294967296);
            },
            Err(_) => {},
        }
    }
}

proof fn lemma_commit_rd_preserves_shape(
    s: ThreadState,
    dst: Reg64,
    computed: Result<int, StepFault>,
)
    requires
        spec_state_well_formed(s),
        spec_result_int_in_range(computed, 18446744073709551616),
    ensures
        match spec_commit_rd(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.rd.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_rd(s, dst.id, v);
                lemma_opt_seq_bounded_update(s.rd, dst.id as int, v, 18446744073709551616);
            },
            Err(_) => {},
        }
    }
}

proof fn lemma_commit_f_preserves_shape(
    s: ThreadState,
    dst: RegF32,
    computed: Result<int, StepFault>,
)
    requires
        spec_state_well_formed(s),
        spec_result_int_in_range(computed, 4294967296),
    ensures
        match spec_commit_f(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.f.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_f(s, dst.id, v);
                lemma_opt_seq_bounded_update(s.f, dst.id as int, v, 4294967296);
            },
            Err(_) => {},
        }
    }
}

proof fn lemma_commit_p_preserves_shape(
    s: ThreadState,
    dst: Pred,
    computed: Result<bool, StepFault>,
)
    requires
        spec_state_well_formed(s),
    ensures
        match spec_commit_p(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.p.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_p(s, dst.id, v);
                assert(t.p.len() == s.p.len());
                assert(t.p.update(dst.id as int, Some(v)).len() == s.p.len());
            },
            Err(_) => {},
        }
    }
}

proof fn lemma_store_u32_le_wf(mem: Map<int, int>, addr: int, word: int)
    requires
        spec_mem_well_formed(mem),
        0 <= addr && addr + 4 <= 18446744073709551616,
    ensures
        spec_mem_well_formed(spec_store_u32_le(mem, addr, word)),
{
    broadcast use vstd::map::group_map_lemmas;

    vstd::arithmetic::div_mod::lemma_mod_bound(word, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 256, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 65536, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 16777216, 256);
    let m0 = mem.insert(addr, word % 256);
    let m1 = m0.insert(addr + 1, (word / 256) % 256);
    let m2 = m1.insert(addr + 2, (word / 65536) % 256);
    let m3 = m2.insert(addr + 3, (word / 16777216) % 256);
    // Work backward from the final domain: each new key gets a bounded byte
    // from its insertion, and every other key must already occur in mem. The
    // address premise covers all four keys, including a newly added last byte.
    assert forall|k: int| #[trigger] m3.dom().contains(k) implies 0 <= k && k < 18446744073709551616
        && 0 <= m3[k] && m3[k] < 256 by {
        if k == addr + 3 {
            assert(m3.dom().contains(k));
            assert(m3[k] == (word / 16777216) % 256);
        } else if k == addr + 2 {
            assert(m2.dom().contains(k));
            assert(m3[k] == m2[k]);
        } else if k == addr + 1 {
            assert(m1.dom().contains(k));
            assert(m2.dom().contains(k));
            assert(m3[k] == m1[k]);
        } else if k == addr {
            assert(m0.dom().contains(k));
            assert(m1.dom().contains(k));
            assert(m2.dom().contains(k));
            assert(m3[k] == m0[k]);
        } else {
            assert(mem.dom().contains(k));
        }
    }
}

proof fn lemma_store_global_f32_preserves_shape(s: ThreadState, addr_rd: Reg64, val_f: RegF32)
    requires
        spec_state_well_formed(s),
    ensures
        match spec_store_global_f32(s, addr_rd, val_f) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    match spec_current_rd(s, addr_rd) {
        Err(_) => {},
        Ok(addr) => {
            if addr < 0 || addr > 18446744073709551616 - 4 {
            } else if addr % 4 != 0 {
            } else {
                lemma_current_f_bounded(s, val_f);
                match spec_current_f(s, val_f) {
                    Err(_) => {},
                    Ok(word) => {
                        lemma_store_u32_le_wf(s.mem, addr, word);
                    },
                }
            }
        },
    }
}

// Read each register case in two parts: bound the successful evaluation,
// then apply the bank's commit lemma. Empty error cases are intentional:
// Err carries no replacement state. spec_step later pairs it with the old one.
/// Executing any instruction from a well-formed state either faults or preserves state
/// well-formedness, register lengths, and `pc`.
pub proof fn lemma_exec_inst_result_well_formed(
    inst: KernelInst,
    ctx: ThreadContext,
    s: ThreadState,
)
    requires
        spec_state_well_formed(s),
    ensures
        match spec_exec_inst(inst, ctx, s) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            if ctx.params_u32.dom().contains(param_id) {
                assert(0 <= (ctx.params_u32[param_id] as int));
                assert((ctx.params_u32[param_id] as int) < 4294967296);
            }
            lemma_commit_r_preserves_shape(
                s,
                dst_r,
                if ctx.params_u32.dom().contains(param_id) {
                    Ok(ctx.params_u32[param_id] as int)
                } else {
                    Err(StepFault::UnboundParam { param_id })
                },
            );
        },
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            if ctx.params_u64.dom().contains(param_id) {
                assert(0 <= (ctx.params_u64[param_id] as int));
                assert((ctx.params_u64[param_id] as int) < 18446744073709551616);
            }
            lemma_commit_rd_preserves_shape(
                s,
                dst_rd,
                if ctx.params_u64.dom().contains(param_id) {
                    Ok(ctx.params_u64[param_id] as int)
                } else {
                    Err(StepFault::UnboundParam { param_id })
                },
            );
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            lemma_read_special_bounded(ctx.coords, reg);
            lemma_commit_r_preserves_shape(s, dst_r, Ok(spec_read_special(ctx.coords, reg)));
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            lemma_read_u32_operand_bounded(src_u32, s.r);
            lemma_commit_r_preserves_shape(s, dst_r, spec_read_u32_operand(src_u32, s.r));
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            lemma_read_f32_operand_bounded(src_f32, s.f);
            lemma_commit_f_preserves_shape(s, dst_f, spec_read_f32_operand(src_f32, s.f));
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap32_bounded(a + b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_add_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap32_bounded(a - b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_sub_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap32_bounded(a * b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_mul_lo_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            lemma_current_r_bounded(s, a_r);
            lemma_read_u32_operand_bounded(b_u32, s.r);
            lemma_current_r_bounded(s, c_r);
            match spec_current_r(s, a_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(b_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => match spec_current_r(s, c_r) {
                        Err(_) => {},
                        Ok(c) => {
                            lemma_wrap32_bounded(a * b + c);
                        },
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_mad_lo_u32(s, a_r, b_u32, c_r));
        },
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_current_r_bounded(s, rhs_r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_current_r(s, rhs_r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_min_u32_bounded(a, b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_min_u32(s, lhs_r, rhs_r));
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    lemma_shl_b32_bounded(a, shift);
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_shl_b32(s, src_r, shift));
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    lemma_shr_u32_bounded(a, shift);
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_shr_u32(s, src_r, shift));
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    lemma_and_b32_bounded(a, mask);
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_and_b32(s, src_r, mask));
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_xor_b32_bounded(a, b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_xor_b32(s, lhs_r, rhs_u32));
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            lemma_read_u32_operand_bounded(a_u32, s.r);
            lemma_read_u32_operand_bounded(b_u32, s.r);
            match spec_current_p(s, pred) {
                Err(_) => {},
                Ok(_) => match spec_read_u32_operand(a_u32, s.r) {
                    Err(_) => {},
                    Ok(a) => match spec_read_u32_operand(b_u32, s.r) {
                        Err(_) => {},
                        Ok(b) => {
                            assert(0 <= a && a < 4294967296);
                            assert(0 <= b && b < 4294967296);
                        },
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_selp_u32(s, a_u32, b_u32, pred));
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            lemma_read_f32_operand_bounded(a_f32, s.f);
            lemma_current_f_bounded(s, b_f);
            match spec_current_p(s, pred) {
                Err(_) => {},
                Ok(_) => match spec_read_f32_operand(a_f32, s.f) {
                    Err(_) => {},
                    Ok(a) => match spec_current_f(s, b_f) {
                        Err(_) => {},
                        Ok(b) => {
                            assert(0 <= a && a < 4294967296);
                            assert(0 <= b && b < 4294967296);
                        },
                    },
                },
            }
            lemma_commit_f_preserves_shape(s, dst_f, spec_eval_selp_f32(s, a_f32, b_f, pred));
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    assert(0 <= a && a < 4294967296);
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_current_r(s, src_r));
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            lemma_current_rd_bounded(s, lhs_rd);
            lemma_current_rd_bounded(s, rhs_rd);
            match spec_current_rd(s, lhs_rd) {
                Err(_) => {},
                Ok(a) => match spec_current_rd(s, rhs_rd) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap64_bounded(a + b);
                    },
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_add_u64(s, lhs_rd, rhs_rd));
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            lemma_current_rd_bounded(s, lhs_rd);
            match spec_current_rd(s, lhs_rd) {
                Err(_) => {},
                Ok(a) => {
                    lemma_wrap64_bounded(a + imm64 as int);
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_add_u64_imm(s, lhs_rd, imm64));
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            lemma_current_rd_bounded(s, src_rd);
            if let Ok(a) = spec_current_rd(s, src_rd) {
                lemma_or_b64(a as u64, imm64);
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_or_b64_imm(s, src_rd, imm64));
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap64_bounded(a * b);
                    },
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_mul_wide_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            lemma_commit_p_preserves_shape(s, dst_p, spec_eval_setp_u32(s, op, lhs_r, rhs_u32));
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            lemma_current_rd_bounded(s, addr_rd);
            match spec_current_rd(s, addr_rd) {
                Err(_) => {},
                Ok(addr) => {
                    if addr < 0 || addr > 18446744073709551616 - 4 {
                    } else if addr % 4 != 0 {
                    } else {
                        match spec_first_uninit_byte(s.mem, addr, 4) {
                            Some(_) => {},
                            None => {
                                lemma_load_u32_le_bounded(s.mem, addr);
                            },
                        }
                    }
                },
            }
            lemma_commit_f_preserves_shape(s, dst_f, spec_load_global_f32(s, addr_rd));
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => {
            lemma_store_global_f32_preserves_shape(s, addr_rd, val_f);
        },
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => {
            bf16::lemma_load(ctx, s, dst_f, tmp_h, addr_rd, 0);
        },
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => {
            bf16::lemma_store_effects(ctx, s, addr_rd, tmp_h, val_f, 0);
        },
        _ => if let Some(dst) = scalar::spec_scalar_dst(inst) {
            // A request can be any int. It is the resolved word, not the
            // request, whose bound permits this update of the F32 bank.
            scalar::lemma_scalar_word(inst, ctx, s);
            lemma_commit_f_preserves_shape(
                ThreadState { scalar_ordinal: s.scalar_ordinal + 1, ..s },
                dst,
                scalar::spec_scalar_word(inst, ctx, s),
            );
        },
    }
}

/// Every instruction outside the supported subset faults with `UnsupportedInstruction`.
pub proof fn lemma_unsupported_inst_faults(inst: KernelInst, ctx: ThreadContext, s: ThreadState)
    requires
        !spec_supported_inst(inst),
    ensures
        spec_exec_inst(inst, ctx, s) is Err,
        match spec_exec_inst(inst, ctx, s) {
            Err(StepFault::UnsupportedInstruction) => true,
            _ => false,
        },
{
    match inst {
        KernelInst::LoadParamTensorMap { .. }
        | KernelInst::SmemBase { .. }
        | KernelInst::Ex2ApproxF32 { ftz: false, .. }
        | KernelInst::CvtRnBf16x2F32 { .. }
        | KernelInst::ShflSyncBflyF32 { .. }
        | KernelInst::LdMatrixX4B16 { .. }
        | KernelInst::StMatrixX4B16 { .. }
        | KernelInst::TmaLoadG2S { .. }
        | KernelInst::TmaStoreS2G { .. }
        | KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::BarSync
        | KernelInst::MbarrierInit { .. }
        | KernelInst::FenceMbarrierInitReleaseCluster
        | KernelInst::MbarrierArriveExpectTx { .. }
        | KernelInst::MbarrierArrive { .. }
        | KernelInst::MbarrierWaitParity { .. }
        | KernelInst::SetMaxNReg { .. }
        | KernelInst::MmaSyncBf16M16N8K16 { .. }
        | KernelInst::WgmmaFence
        | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { .. }
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => {},
        _ => {},
    }
}

// The upper bound is inclusive because fallthrough can reach lines.len().
// Branches need lookup soundness only on a hit: a miss faults without moving
// the PC. No assumption about well-scoped branches is needed for preservation.
/// One concrete step preserves state well-formedness, register lengths, and the program
/// counter bound whenever the input lies in `[0, lines.len()]`.
pub proof fn lemma_step_result_well_formed(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
)
    requires
        spec_state_well_formed(s),
        s.pc <= lines.len(),
    ensures
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) | StepOutcome::Terminated(t) | StepOutcome::Faulted(t, _) => {
                &&& spec_state_well_formed(t)
                &&& spec_same_register_shape(s, t)
                &&& t.pc <= lines.len()
            },
        },
{
    if s.pc >= lines.len() {
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Label { .. } => {},
            FlatPtxLine::Inst { inst } => {
                lemma_exec_inst_result_well_formed(inst, ctx, s);
            },
            FlatPtxLine::Branch { target_label } => {
                match spec_find_label(lines, target_label) {
                    Some(j) => {
                        lemma_find_label_sound(lines, target_label, j);
                    },
                    None => {},
                }
            },
            FlatPtxLine::BranchIf { pred, negated, target_label } => {
                match spec_find_label(lines, target_label) {
                    Some(j) => {
                        lemma_find_label_sound(lines, target_label, j);
                    },
                    None => {},
                }
            },
            FlatPtxLine::Ret => {},
        }
    }
}

// ============================================================================
// 11b. Memory Event Soundness & Provenance Lemmas
// ============================================================================
proof fn lemma_u32_le_bytes_shape(word: int)
    ensures
        spec_u32_le_bytes(word).len() == 4,
        forall|i: int|
            0 <= i < 4 ==> 0 <= spec_u32_le_bytes(word)[i] && spec_u32_le_bytes(word)[i] < 256,
{
    broadcast use vstd::seq::group_seq_lemmas;

    vstd::arithmetic::div_mod::lemma_mod_bound(word, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 256, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 65536, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 16777216, 256);
    assert(spec_u32_le_bytes(word).len() == 4);
    assert forall|i: int| 0 <= i < 4 implies 0 <= spec_u32_le_bytes(word)[i] && spec_u32_le_bytes(
        word,
    )[i] < 256 by {
        if i == 0 {
            assert(spec_u32_le_bytes(word)[i] == word % 256);
        } else if i == 1 {
            assert(spec_u32_le_bytes(word)[i] == (word / 256) % 256);
        } else if i == 2 {
            assert(spec_u32_le_bytes(word)[i] == (word / 65536) % 256);
        } else {
            assert(spec_u32_le_bytes(word)[i] == (word / 16777216) % 256);
        }
    }
}

proof fn lemma_mem_bytes_le_shape(mem: Map<int, int>, addr: int)
    ensures
        spec_mem_bytes_le(mem, addr).len() == 4,
        forall|i: int|
            0 <= i < 4 ==> 0 <= spec_mem_bytes_le(mem, addr)[i] && spec_mem_bytes_le(mem, addr)[i]
                < 256,
{
    broadcast use vstd::seq::group_seq_lemmas;

    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr], 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr + 1], 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr + 2], 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(mem[addr + 3], 256);
    assert(spec_mem_bytes_le(mem, addr).len() == 4);
    assert forall|i: int| 0 <= i < 4 implies 0 <= spec_mem_bytes_le(mem, addr)[i]
        && spec_mem_bytes_le(mem, addr)[i] < 256 by {
        if i == 0 {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr] % 256);
        } else if i == 1 {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr + 1] % 256);
        } else if i == 2 {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr + 2] % 256);
        } else {
            assert(spec_mem_bytes_le(mem, addr)[i] == mem[addr + 3] % 256);
        }
    }
}

// The two implications partition events by direction. A load explains both
// its bytes and the new register from the old map. A store explains both its
// bytes and the new map from the old register. Neither establishes ownership:
// effects::f32_accesses_allowed checks the trace against declared buffers.
/// Address, transferred bytes, and committed state are tied to the same fetched
/// instruction. Widening uses the loaded bits; narrowing uses the resolved result.
pub open spec fn spec_mem_event_fields(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
    e: MemoryEvent,
) -> bool {
    &&& spec_is_next(lines, ctx, s)
    &&& s.pc < lines.len()
    &&& e.step_index == step_index
    &&& e.pc == s.pc
    &&& (e.width == 2 && e.addr % 2 == 0) || (e.width == 4 && e.addr % 4 == 0)
    &&& 0 <= e.addr && e.addr + e.width <= 18446744073709551616
    &&& e.bytes.len() == e.width
    &&& forall|i: int| 0 <= i < e.width ==> 0 <= #[trigger] e.bytes[i] < 256
    &&& (!e.is_write ==> match lines[s.pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } } => {
            let h = spec_load_u16_le(s.mem, e.addr);
            &&& e.width == 2
            &&& spec_current_rd(s, addr_rd) == Ok(e.addr)
            &&& spec_bytes_initialized(s.mem, e.addr, 2)
            &&& e.bytes == seq![s.mem[e.addr] % 256, s.mem[e.addr + 1] % 256]
            &&& crate::hardware::scalar::cvt_f32_bf16(ctx.target_arch, h).allows(h * 65536)
            &&& tmp_h.id < s.h.len() && dst_f.id < s.f.len()
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(
                ThreadState {
                    pc: s.pc + 1,
                    h: s.h.update(tmp_h.id as int, Some(h)),
                    f: s.f.update(dst_f.id as int, Some(h * 65536)),
                    ..s
                },
            )
        },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f, addr_rd } } => {
            &&& e.width == 4
            &&& spec_current_rd(s, addr_rd) == Ok(e.addr)
            &&& spec_bytes_initialized(s.mem, e.addr, 4)
            &&& e.bytes =~= spec_mem_bytes_le(s.mem, e.addr)
            &&& match spec_step(lines, ctx, s) {
                StepOutcome::Next(t) => {
                    &&& t.pc == s.pc + 1
                    &&& t.mem =~= s.mem
                    &&& t.f =~= s.f.update(dst_f.id as int, Some(spec_load_u32_le(s.mem, e.addr)))
                    &&& t.p =~= s.p
                    &&& t.h =~= s.h
                    &&& t.r =~= s.r
                    &&& t.rd =~= s.rd
                },
                _ => false,
            }
        },
        _ => false,
    })
    &&& (e.is_write ==> match lines[s.pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } } => {
            let h = e.bytes[0] + 256 * e.bytes[1];
            &&& e.width == 2
            &&& spec_current_rd(s, addr_rd) == Ok(e.addr)
            &&& spec_current_f(s, val_f) matches Ok(x) && {
                let profile = crate::hardware::scalar::cvt_rn_bf16_f32(ctx.target_arch, x);
                &&& scalar::spec_resolve_scalar(profile, (ctx.scalar_choices)(s.scalar_ordinal))
                    == Ok(h)
                &&& profile.allows(h)
            }
            &&& tmp_h.id < s.h.len()
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(
                ThreadState {
                    pc: s.pc + 1,
                    scalar_ordinal: s.scalar_ordinal + 1,
                    h: s.h.update(tmp_h.id as int, Some(h)),
                    mem: s.mem.insert(e.addr, e.bytes[0]).insert(e.addr + 1, e.bytes[1]),
                    ..s
                },
            )
        },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } } => {
            &&& e.width == 4
            &&& match spec_current_rd(s, addr_rd) {
                Ok(addr) => {
                    addr == e.addr && match spec_current_f(s, val_f) {
                        Ok(word) => {
                            e.bytes =~= spec_u32_le_bytes(word) && match spec_step(lines, ctx, s) {
                                StepOutcome::Next(t) => {
                                    &&& t.pc == s.pc + 1
                                    &&& t.mem =~= spec_store_u32_le(s.mem, e.addr, word)
                                    &&& t.p =~= s.p
                                    &&& t.h =~= s.h
                                    &&& t.r =~= s.r
                                    &&& t.rd =~= s.rd
                                    &&& t.f =~= s.f
                                },
                                _ => false,
                            }
                        },
                        Err(_) => false,
                    }
                },
                Err(_) => false,
            }
        },
        _ => false,
    })
}

pub proof fn lemma_step_mem_event_fields(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
    e: MemoryEvent,
)
    requires
        spec_step_mem_event(lines, ctx, s, step_index) == Some(e),
    ensures
        e.step_index == step_index,
        spec_mem_event_fields(lines, ctx, s, step_index, e),
{
    hide(crate::hardware::scalar::cvt_rn_bf16_f32);
    hide(crate::hardware::scalar::cvt_f32_bf16);
    match lines[s.pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } } => {
            bf16::lemma_load(ctx, s, dst_f, tmp_h, addr_rd, step_index);
            assert forall|i: int| 0 <= i < e.width implies 0 <= #[trigger] e.bytes[i] < 256 by {
                assert(i == 0 || i == 1);
            }
        },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } } => {
            bf16::lemma_store_effects(ctx, s, addr_rd, tmp_h, val_f, step_index);
            assert forall|i: int| 0 <= i < e.width implies 0 <= #[trigger] e.bytes[i] < 256 by {
                assert(i == 0 || i == 1);
            }
        },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f, addr_rd } } => {
            // The event guard required Next. Work backward through commit to
            // exclude every load error, then turn the failed search for a hole
            // into positive evidence for all four byte lookups.
            assert(spec_load_global_f32(s, addr_rd) is Ok);
            assert(spec_first_uninit_byte(s.mem, e.addr, 4) == None);
            lemma_first_uninit_byte_none_iff_initialized(s.mem, e.addr, 4);
            lemma_mem_bytes_le_shape(s.mem, e.addr);
        },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } } => {
            match spec_current_f(s, val_f) {
                Ok(word) => lemma_u32_le_bytes_shape(word),
                Err(_) => {},
            }
        },
        _ => {},
    }
}

/// Completeness as well as soundness: every successful global access produces an event.
pub proof fn lemma_step_mem_event_iff_access(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
)
    ensures
        (spec_step_mem_event(lines, ctx, s, step_index) is Some) <==> (spec_is_next(lines, ctx, s)
            && s.pc < lines.len() && spec_fetched_access(lines[s.pc as int]) is Some),
{
    if s.pc < lines.len() {
        match lines[s.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { .. } } => {},
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { .. } } => {},
            FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { .. } } => {},
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { .. } } => {},
            _ => {},
        }
    }
}

proof fn lemma_collect_trace_events_provenance_from(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_base: nat,
    n: nat,
)
    ensures
        spec_trace_events_have_provenance(
            lines,
            ctx,
            s,
            step_base,
            n,
            spec_collect_trace_events_from(lines, ctx, s, step_base, n),
        ),
    decreases n,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    let events = spec_collect_trace_events_from(lines, ctx, s, step_base, n);
    if n > 0 && spec_is_next(lines, ctx, s) {
        let t = spec_next_state(lines, ctx, s);
        assert(spec_step(lines, ctx, s) == StepOutcome::Next(t));
        let rest = spec_collect_trace_events_from(lines, ctx, t, step_base + 1, (n - 1) as nat);
        lemma_collect_trace_events_provenance_from(lines, ctx, t, step_base + 1, (n - 1) as nat);
        let head = spec_step_mem_event(lines, ctx, s, step_base);
        // Removing the first step always shifts the time origin by one but
        // shifts list positions by offset (zero or one). Inducting with an
        // arbitrary step_base keeps the tail's recorded step numbers intact.
        let offset: int = if head is Some {
            1
        } else {
            0
        };
        if let Some(e) = head {
            lemma_step_mem_event_fields(lines, ctx, s, step_base, e);
            assert(events == seq![e] + rest);
        } else {
            assert(events == rest);
        }
        assert(events.len() == offset + rest.len());
        assert forall|i: int| 0 <= i < events.len() implies {
            let e = #[trigger] events[i];
            let pre = spec_trace_state_after(lines, ctx, s, (e.step_index - step_base) as nat);
            &&& step_base <= e.step_index < step_base + n
            &&& spec_step_mem_event(lines, ctx, pre, e.step_index) == Some(e)
            &&& forall|j: int|
                i < j < events.len() ==> e.step_index < #[trigger] events[j].step_index
        } by {
            let e = events[i];
            if i < offset {
                assert(e.step_index == step_base);
            } else {
                assert(0 <= i - offset < rest.len());
                // Naming the tail lookup instantiates the induction hypothesis
                // for that event. Its lower bound justifies subtracting the
                // new origin before converting the replay length to nat.
                assert(e == rest[i - offset]);
                assert(step_base + 1 <= e.step_index);
                assert(spec_trace_state_after(lines, ctx, s, (e.step_index - step_base) as nat)
                    == spec_trace_state_after(
                    lines,
                    ctx,
                    t,
                    (e.step_index - (step_base + 1)) as nat,
                ));
            }
            assert forall|j: int| i < j < events.len() implies e.step_index
                < #[trigger] events[j].step_index by {
                // Since j > i, j is always in the tail. For a head event the
                // tail's lower bound suffices; otherwise use its strict order.
                assert(0 <= j - offset < rest.len());
                assert(events[j] == rest[j - offset]);
            }
        }
    }
}

/// Each recorded event identifies a distinct successful step, its pre-state operands
/// and its committed update.
pub proof fn lemma_trace_events_provenance(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events),
    ensures
        spec_trace_events_have_provenance(lines, ctx, s0, 0, n, events),
        forall|i: int|
            0 <= i < events.len() ==> {
                let e = #[trigger] events[i];
                let pre = spec_trace_state_after(lines, ctx, s0, e.step_index);
                spec_mem_event_fields(lines, ctx, pre, e.step_index, e)
            },
{
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    lemma_collect_trace_events_provenance_from(lines, ctx, s0, 0, n);
    assert forall|i: int| 0 <= i < events.len() implies {
        let e = #[trigger] events[i];
        let pre = spec_trace_state_after(lines, ctx, s0, e.step_index);
        spec_mem_event_fields(lines, ctx, pre, e.step_index, e)
    } by {
        let e = events[i];
        let pre = spec_trace_state_after(lines, ctx, s0, e.step_index);
        lemma_step_mem_event_fields(lines, ctx, pre, e.step_index, e);
    }
}

// Induct on the distance k to the chosen step, not its unknown list position.
// Increasing step_base and decreasing k preserves the absolute timestamp.
// Only a preceding access shifts the witness index in the returned sequence.
/// The converse: even a store of unchanged bytes cannot be omitted from a finite trace.
proof fn lemma_collect_trace_events_complete(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_base: nat,
    n: nat,
    k: nat,
    e: MemoryEvent,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, s, n, outcome),
        k < n,
        spec_step_mem_event(lines, ctx, spec_trace_state_after(lines, ctx, s, k), step_base + k)
            == Some(e),
    ensures
        spec_collect_trace_events_from(lines, ctx, s, step_base, n).contains(e),
    decreases k,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let events = spec_collect_trace_events_from(lines, ctx, s, step_base, n);
    let t = spec_next_state(lines, ctx, s);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(t));
    if k == 0 {
        assert(spec_step_mem_event(lines, ctx, s, step_base) == Some(e));
        assert(events.len() > 0 && events[0] == e);
    } else {
        let rest = spec_collect_trace_events_from(lines, ctx, t, step_base + 1, (n - 1) as nat);
        lemma_collect_trace_events_complete(
            lines,
            ctx,
            t,
            step_base + 1,
            (n - 1) as nat,
            (k - 1) as nat,
            e,
            outcome,
        );
        if let Some(head) = spec_step_mem_event(lines, ctx, s, step_base) {
            assert(events == seq![head] + rest);
            let i = choose|i: int| 0 <= i < rest.len() && rest[i] == e;
            assert(i + 1 < events.len() && events[i + 1] == e);
        }
    }
}

/// No committed memory event from the successful prefix is missing from the trace.
pub proof fn lemma_trace_events_complete(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
    k: nat,
    e: MemoryEvent,
)
    requires
        spec_trace_events(lines, ctx, s0, n, events),
        k < n,
        spec_step_mem_event(lines, ctx, spec_trace_state_after(lines, ctx, s0, k), k) == Some(e),
    ensures
        events.contains(e),
{
    lemma_collect_trace_events_complete(
        lines,
        ctx,
        s0,
        0,
        n,
        k,
        e,
        spec_trace_outcome(lines, ctx, s0, n),
    );
}

/// A failed step commits no global memory event.
pub proof fn lemma_faulted_step_no_event(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
)
    requires
        spec_step(lines, ctx, s) is Faulted,
    ensures
        spec_step_mem_event(lines, ctx, s, step_index) == None,
        match spec_step(lines, ctx, s) {
            StepOutcome::Faulted(t, _) => spec_state_eq(t, s),
            _ => false,
        },
{
    lemma_state_eq_refl(s);
}

/// A valid store emits a write with its actual operand bytes, independently of whether
/// any memory byte changes.
pub proof fn lemma_write_event_from_store_operands(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
    addr_rd: Reg64,
    val_f: RegF32,
    addr: int,
    word: int,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
        }),
        spec_current_rd(s, addr_rd) == Ok(addr),
        spec_current_f(s, val_f) == Ok(word),
        0 <= addr && addr + 4 <= 18446744073709551616,
        addr % 4 == 0,
    ensures
        spec_step_mem_event(lines, ctx, s, step_index) == Some(
            MemoryEvent {
                step_index,
                pc: s.pc,
                is_write: true,
                addr,
                width: 4,
                bytes: spec_u32_le_bytes(word),
            },
        ),
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => t.mem =~= spec_store_u32_le(s.mem, addr, word),
            _ => false,
        },
{
    assert(spec_store_global_f32(s, addr_rd, val_f) is Ok);
}

/// Re-inserting the exact bytes already stored in a well-formed byte map leaves memory
/// extensionally equal: a same-value store changes no byte yet still commits an event.
proof fn lemma_store_u32_le_same_bytes(mem: Map<int, int>, addr: int, word: int)
    requires
        spec_mem_well_formed(mem),
        spec_bytes_initialized(mem, addr, 4),
        spec_u32_le_bytes(word) =~= spec_mem_bytes_le(mem, addr),
    ensures
        spec_store_u32_le(mem, addr, word) =~= mem,
{
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    reveal_with_fuel(spec_bytes_initialized, 6);
    // Unfolding the fixed four-byte check shows insertion adds no keys.
    // Well-formedness is needed too: agreement modulo 256 implies agreement
    // with the old map value only because that value is already a byte.
    assert(mem.dom().contains(addr));
    assert(mem.dom().contains(addr + 1));
    assert(mem.dom().contains(addr + 2));
    assert(mem.dom().contains(addr + 3));
    assert(0 <= mem[addr] && mem[addr] < 256);
    assert(0 <= mem[addr + 1] && mem[addr + 1] < 256);
    assert(0 <= mem[addr + 2] && mem[addr + 2] < 256);
    assert(0 <= mem[addr + 3] && mem[addr + 3] < 256);
    assert(spec_u32_le_bytes(word)[0] == mem[addr] % 256);
    assert(spec_u32_le_bytes(word)[1] == mem[addr + 1] % 256);
    assert(spec_u32_le_bytes(word)[2] == mem[addr + 2] % 256);
    assert(spec_u32_le_bytes(word)[3] == mem[addr + 3] % 256);
    assert(word % 256 == mem[addr]);
    assert((word / 256) % 256 == mem[addr + 1]);
    assert((word / 65536) % 256 == mem[addr + 2]);
    assert((word / 16777216) % 256 == mem[addr + 3]);
    let m0 = mem.insert(addr, word % 256);
    let m1 = m0.insert(addr + 1, (word / 256) % 256);
    let m2 = m1.insert(addr + 2, (word / 65536) % 256);
    let m3 = m2.insert(addr + 3, (word / 16777216) % 256);
    assert(spec_store_u32_le(mem, addr, word) =~= m3);
    assert(m0 =~= mem);
    assert(m1 =~= mem);
    assert(m2 =~= mem);
    assert(m3 =~= mem);
}

/// A successful store whose value bytes equal the pre-state memory bytes still produces a
/// write event with the actual operand address/width/bytes, while committed memory stays
/// extensionally equal to the pre-state.
pub proof fn lemma_same_value_store_observable(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    step_index: nat,
    addr_rd: Reg64,
    val_f: RegF32,
    addr: int,
    word: int,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
        }),
        spec_current_rd(s, addr_rd) == Ok(addr),
        spec_current_f(s, val_f) == Ok(word),
        0 <= addr && addr + 4 <= 18446744073709551616,
        addr % 4 == 0,
        spec_mem_well_formed(s.mem),
        spec_bytes_initialized(s.mem, addr, 4),
        spec_u32_le_bytes(word) =~= spec_mem_bytes_le(s.mem, addr),
    ensures
        match spec_step_mem_event(lines, ctx, s, step_index) {
            Some(e) => {
                &&& e.step_index == step_index
                &&& e.pc == s.pc
                &&& e.is_write
                &&& e.addr == addr
                &&& e.width == 4
                &&& e.bytes =~= spec_u32_le_bytes(word)
                &&& e.bytes =~= spec_mem_bytes_le(s.mem, addr)
            },
            None => false,
        },
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) => t.mem =~= s.mem,
            _ => false,
        },
{
    lemma_write_event_from_store_operands(lines, ctx, s, step_index, addr_rd, val_f, addr, word);
    lemma_store_u32_le_same_bytes(s.mem, addr, word);
}

/// An infinite two-line loop has no finite `spec_trace_ends` witness for any length or
/// outcome; divergence is kept separate from fault and termination and no progress or
/// termination assumption is introduced.
proof fn lemma_loop2_no_trace_ends(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s0: ThreadState,
    s1: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        lines.len() == 2,
        lines[0] == (FlatPtxLine::Label { id: 0 }),
        lines[1] == (FlatPtxLine::Branch { target_label: 0 }),
        s0.pc == 0,
        s1.pc == 1,
        s0.p =~= s1.p,
        s0.h =~= s1.h,
        s0.r =~= s1.r,
        s0.rd =~= s1.rd,
        s0.f =~= s1.f,
        s0.mem =~= s1.mem,
    ensures
        !spec_trace_ends(lines, ctx, s0, n, outcome),
        !spec_trace_ends(lines, ctx, s1, n, outcome),
    decreases n,
{
    broadcast use vstd::seq::group_seq_lemmas;

    reveal_with_fuel(spec_find_label_from, 5);
    assert(spec_find_label(lines, 0) == Some(0));
    // Prove the claim at both PCs together. One step switches cases, so
    // induction on the proposed finite length needs no parity argument.
    // The decreasing measure belongs to the proof, not the looping thread.
    let s0_next = spec_with_pc(s0, 1);
    let s1_next = spec_with_pc(s1, 0);
    assert(spec_step(lines, ctx, s0) == StepOutcome::Next(s0_next));
    assert(spec_step(lines, ctx, s1) == StepOutcome::Next(s1_next));
    if n == 0 {
    } else {
        lemma_loop2_no_trace_ends(lines, ctx, s0, s0_next, (n - 1) as nat, outcome);
        lemma_loop2_no_trace_ends(lines, ctx, s1_next, s1, (n - 1) as nat, outcome);
    }
}

// ============================================================================
// 12. Concrete Verified Examples (Positive & Negative)
// ============================================================================
spec fn ex_reg(id: u32) -> Reg32 {
    Reg32 { id }
}

spec fn ex_rd(id: u32) -> Reg64 {
    Reg64 { id }
}

spec fn ex_f(id: u32) -> RegF32 {
    RegF32 { id }
}

spec fn ex_pred(id: u32) -> Pred {
    Pred { id }
}

spec fn ex_imm(val: u32) -> U32Operand {
    U32Operand::Imm { val }
}

spec fn ex_inst(inst: KernelInst) -> FlatPtxLine {
    FlatPtxLine::Inst { inst }
}

// A fixture for local step proofs, not a valid launch witness: even the
// grid extents are zero. The proofs below supply just the data each step reads.
spec fn ex_zero_context() -> ThreadContext {
    ThreadContext {
        target_arch: TargetArch::Sm90a,
        scalar_choices: |_: nat| 0int,
        coords: ThreadCoords {
            tid_x: 0,
            tid_y: 0,
            tid_z: 0,
            lane_id: 0,
            cta_x: 0,
            cta_y: 0,
            cta_z: 0,
            ncta_x: 0,
            ncta_y: 0,
            ncta_z: 0,
        },
        params_u32: Map::<u32, u32>::empty(),
        params_u64: Map::<u32, u64>::empty(),
    }
}

spec fn ex_state(
    pc: nat,
    p: Seq<Option<bool>>,
    r: Seq<Option<int>>,
    rd: Seq<Option<int>>,
    f: Seq<Option<int>>,
    mem: Map<int, int>,
) -> ThreadState {
    ThreadState { pc, scalar_ordinal: 0, p, h: Seq::<Option<int>>::empty(), r, rd, f, mem }
}

/// Every special-register coordinate is read from the actual `ThreadCoords` value.
proof fn example_special_register_coordinates() {
    let coords = ThreadCoords {
        tid_x: 11,
        tid_y: 12,
        tid_z: 13,
        lane_id: 14,
        cta_x: 15,
        cta_y: 16,
        cta_z: 17,
        ncta_x: 18,
        ncta_y: 19,
        ncta_z: 20,
    };
    assert(spec_read_special(coords, SpecialReg::TidX) == 11);
    assert(spec_read_special(coords, SpecialReg::TidY) == 12);
    assert(spec_read_special(coords, SpecialReg::TidZ) == 13);
    assert(spec_read_special(coords, SpecialReg::LaneId) == 14);
    assert(spec_read_special(coords, SpecialReg::CtaIdX) == 15);
    assert(spec_read_special(coords, SpecialReg::CtaIdY) == 16);
    assert(spec_read_special(coords, SpecialReg::CtaIdZ) == 17);
    assert(spec_read_special(coords, SpecialReg::NCtaIdX) == 18);
    assert(spec_read_special(coords, SpecialReg::NCtaIdY) == 19);
    assert(spec_read_special(coords, SpecialReg::NCtaIdZ) == 20);
}

/// Initial registers and predicates are uninitialized; a short concrete trace reaches
/// `Ret` after two successful steps.
proof fn example_initial_state_and_trace() {
    reveal_with_fuel(spec_trace_ends, 4);
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::MovU32 { dst_r: ex_reg(0), src_u32: ex_imm(10) }),
        ex_inst(
            KernelInst::SetpU32 {
                dst_p: ex_pred(0),
                op: CmpOp::Lt,
                lhs_r: ex_reg(0),
                rhs_u32: ex_imm(20),
            },
        ),
        FlatPtxLine::Ret,
    ];
    let ctx = ex_zero_context();
    let s0 = spec_initial_state_for_counts(1, 0, 1, 0, 0, Map::empty());
    assert(s0.r[0] is None && s0.p[0] is None);
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.pc == 1 && s1.r[0] == Some(10));
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.pc == 2 && s2.p[0] == Some(true));
    assert(spec_is_terminated(lines, ctx, s2));
    assert(spec_trace_ends(lines, ctx, s0, 2, StepOutcome::Terminated(s2)));
}

/// Parameter bindings supply concrete 32-bit and 64-bit values.
proof fn example_param_binding() {
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::LoadParamU32 { dst_r: ex_reg(0), param_id: 3 }),
        ex_inst(KernelInst::LoadParamU64 { dst_rd: ex_rd(0), param_id: 4 }),
    ];
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm90a,
        scalar_choices: |_: nat| 0int,
        coords: ex_zero_context().coords,
        params_u32: Map::empty().insert(3, 17),
        params_u64: Map::empty().insert(4, 1099511627776),
    };
    let s0 = spec_initial_state_for_counts(0, 0, 1, 1, 0, Map::empty());
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.pc == 1 && s1.r[0] == Some(17));
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.pc == 2 && s2.rd[0] == Some(1099511627776));
}

spec fn ex_two_branches() -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::BranchIf { pred: ex_pred(0), negated: false, target_label: 4 },
        ex_inst(KernelInst::MovU32 { dst_r: ex_reg(1), src_u32: ex_imm(99) }),
        ex_inst(KernelInst::MovU32 { dst_r: ex_reg(2), src_u32: ex_imm(88) }),
        FlatPtxLine::Branch { target_label: 6 },
        FlatPtxLine::Label { id: 4 },
        ex_inst(KernelInst::MovU32 { dst_r: ex_reg(2), src_u32: ex_imm(42) }),
        FlatPtxLine::Label { id: 6 },
        FlatPtxLine::Ret,
    ]
}

proof fn lemma_example_branches_resolve()
    ensures
        spec_branches_well_scoped(ex_two_branches()),
{
    let lines = ex_two_branches();
    assert(spec_branches_well_scoped(lines)) by {
        assert(lines[0] == (FlatPtxLine::BranchIf {
            pred: ex_pred(0),
            negated: false,
            target_label: 4,
        }));
        assert(lines[3] == (FlatPtxLine::Branch { target_label: 6 }));
        assert(lines[4] == (FlatPtxLine::Label { id: 4 }));
        assert(lines[6] == (FlatPtxLine::Label { id: 6 }));
        assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
            FlatPtxLine::Branch { target_label }
            | FlatPtxLine::BranchIf { target_label, .. } => exists|j: int|
                0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                    id: target_label,
                }),
            _ => true,
        } by {
            if i == 0 {
                assert(lines[4] == (FlatPtxLine::Label { id: 4 }));
            } else if i == 3 {
                assert(lines[6] == (FlatPtxLine::Label { id: 6 }));
            }
        }
    }
}

/// The taken branch skips intervening instructions in a well-scoped program.
proof fn example_branch_taken() {
    reveal_with_fuel(spec_find_label_from, 5);
    reveal_with_fuel(spec_trace_ends, 5);
    // The fetched PCs are 0, 4, 5, 6, 7. Both labels count toward the four
    // Next steps; the final Ret does not. Fuel above unfolds the definitions
    // for this proof, not a runtime limit on label search or execution.
    let lines = ex_two_branches();
    lemma_example_branches_resolve();
    assert(spec_branches_well_scoped(lines));
    let ctx = ex_zero_context();
    let s = ex_state(
        0,
        seq![Some(true)],
        seq![None, None, None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s));
    let s1 = spec_next_state(lines, ctx, s);
    assert(s1.pc == 4);
    assert(s1.r[1] is None && s1.r[2] is None);
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.pc == 5);
    assert(spec_is_next(lines, ctx, s2));
    let s3 = spec_next_state(lines, ctx, s2);
    assert(s3.pc == 6 && s3.r[2] == Some(42));
    assert(spec_is_next(lines, ctx, s3));
    let s4 = spec_next_state(lines, ctx, s3);
    assert(s4.pc == 7);
    assert(spec_is_terminated(lines, ctx, s4));
    assert(spec_trace_ends(lines, ctx, s, 4, StepOutcome::Terminated(s4)));
}

/// A negated predicated branch with a true predicate falls through (predicated skip);
/// with a false predicate it takes the branch.
proof fn example_predicated_skip() {
    reveal_with_fuel(spec_find_label_from, 6);
    let lines: Seq<FlatPtxLine> = seq![
        FlatPtxLine::BranchIf { pred: ex_pred(0), negated: true, target_label: 2 },
        ex_inst(KernelInst::MovU32 { dst_r: ex_reg(0), src_u32: ex_imm(42) }),
        FlatPtxLine::Label { id: 2 },
    ];
    let ctx = ex_zero_context();
    let s_true = ex_state(
        0,
        seq![Some(true)],
        seq![None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s_true));
    let s1 = spec_next_state(lines, ctx, s_true);
    assert(s1.pc == 1 && s1.r[0] is None);
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.pc == 2 && s2.r[0] == Some(42));
    let s_false = ex_state(
        0,
        seq![Some(false)],
        seq![None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s_false));
    let s3 = spec_next_state(lines, ctx, s_false);
    assert(s3.pc == 2 && s3.r[0] is None);
}

/// Special register read, shifts, and bitwise mask are concretely interpreted.
proof fn example_bitwise_arithmetic() {
    assert(spec_shl_b32(7, 4) == 112) by (compute_only);
    assert(spec_and_b32(112, 255) == 112) by (compute_only);
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::ReadSpecial { dst_r: ex_reg(0), reg: SpecialReg::TidX }),
        ex_inst(KernelInst::ShlB32 { dst_r: ex_reg(1), src_r: ex_reg(0), shift: 4 }),
        ex_inst(KernelInst::AndB32 { dst_r: ex_reg(2), src_r: ex_reg(1), mask: 255 }),
    ];
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm90a,
        scalar_choices: |_: nat| 0int,
        coords: ThreadCoords {
            tid_x: 7,
            tid_y: 0,
            tid_z: 0,
            lane_id: 0,
            cta_x: 0,
            cta_y: 0,
            cta_z: 0,
            ncta_x: 0,
            ncta_y: 0,
            ncta_z: 0,
        },
        params_u32: Map::<u32, u32>::empty(),
        params_u64: Map::<u32, u64>::empty(),
    };
    let s0 = spec_initial_state_for_counts(0, 0, 3, 0, 0, Map::empty());
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.r[0] == Some(7));
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.r[1] == Some(112));
    assert(spec_is_next(lines, ctx, s2));
    let s3 = spec_next_state(lines, ctx, s2);
    assert(s3.r[2] == Some(112));
}

/// Shift-right, xor, minimum, comparison, and selection on concrete values.
proof fn example_compare_select_and_min() {
    assert(spec_shr_u32(112, 3) == 14) by (compute_only);
    assert(spec_xor_b32(14, 3) == 13) by (compute_only);
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::ShrU32 { dst_r: ex_reg(1), src_r: ex_reg(0), shift: 3 }),
        ex_inst(KernelInst::XorB32 { dst_r: ex_reg(2), lhs_r: ex_reg(1), rhs_u32: ex_imm(3) }),
        ex_inst(KernelInst::MinU32 { dst_r: ex_reg(3), lhs_r: ex_reg(2), rhs_r: ex_reg(0) }),
        ex_inst(
            KernelInst::SetpU32 {
                dst_p: ex_pred(0),
                op: CmpOp::Eq,
                lhs_r: ex_reg(3),
                rhs_u32: ex_imm(13),
            },
        ),
        ex_inst(
            KernelInst::SelpU32 {
                dst_r: ex_reg(4),
                a_u32: ex_imm(100),
                b_u32: ex_imm(200),
                pred: ex_pred(0),
            },
        ),
    ];
    let ctx = ex_zero_context();
    let s0 = ex_state(
        0,
        seq![None],
        seq![Some(112), None, None, None, None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.r[1] == Some(14));
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.r[2] == Some(13));
    assert(spec_is_next(lines, ctx, s2));
    let s3 = spec_next_state(lines, ctx, s2);
    assert(s3.r[3] == Some(13));
    assert(spec_is_next(lines, ctx, s3));
    let s4 = spec_next_state(lines, ctx, s3);
    assert(s4.p[0] == Some(true));
    assert(spec_is_next(lines, ctx, s4));
    let s5 = spec_next_state(lines, ctx, s4);
    assert(s5.r[4] == Some(100));
}

/// Wrapping subtraction and multiplication modulo 2^32.
proof fn example_wrapping_u32() {
    assert(spec_wrap32(7int - 8int) == 4294967295int) by (compute_only);
    assert(spec_wrap32(4294967295int * 2int) == 4294967294int) by (compute_only);
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::SubU32 { dst_r: ex_reg(1), lhs_r: ex_reg(0), rhs_u32: ex_imm(8) }),
        ex_inst(KernelInst::MulLoU32 { dst_r: ex_reg(2), lhs_r: ex_reg(1), rhs_u32: ex_imm(2) }),
    ];
    let ctx = ex_zero_context();
    let s0 = ex_state(
        0,
        Seq::empty(),
        seq![Some(7), None, None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.r[1] == Some(4294967295));
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.r[2] == Some(4294967294));
}

/// Widening, 64-bit addition, immediate addition, and wide multiply.
proof fn example_wide_arithmetic() {
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::CvtU64U32 { dst_rd: ex_rd(0), src_r: ex_reg(0) }),
        ex_inst(KernelInst::AddU64Imm { dst_rd: ex_rd(1), lhs_rd: ex_rd(0), imm64: 2 }),
        ex_inst(KernelInst::AddU64 { dst_rd: ex_rd(2), lhs_rd: ex_rd(0), rhs_rd: ex_rd(1) }),
        ex_inst(
            KernelInst::MulWideU32 {
                dst_rd: ex_rd(3),
                lhs_r: ex_reg(0),
                rhs_u32: ex_imm(4294967295),
            },
        ),
    ];
    let ctx = ex_zero_context();
    let s0 = ex_state(
        0,
        Seq::empty(),
        seq![Some(7)],
        seq![None, None, None, None],
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.rd[0] == Some(7));
    assert(spec_is_next(lines, ctx, s1));
    let s2 = spec_next_state(lines, ctx, s1);
    assert(s2.rd[1] == Some(9));
    assert(spec_is_next(lines, ctx, s2));
    let s3 = spec_next_state(lines, ctx, s2);
    assert(s3.rd[2] == Some(16));
    assert(spec_is_next(lines, ctx, s3));
    let s4 = spec_next_state(lines, ctx, s3);
    assert(s4.rd[3] == Some(30064771065));
}

spec fn ex_or_stmt(site_id: u32, dst: u32, src: u32, imm64: u64) -> KernelStmt {
    KernelStmt::Inst {
        site_id,
        inst: KernelInst::OrB64Imm { dst_rd: ex_rd(dst), src_rd: ex_rd(src), imm64 },
    }
}

// Start with no initialized registers. The second OR overlaps both the
// high and low bits of its source, distinguishing OR from addition and XOR.
proof fn example_or_b64_imm() {
    hide(spec_lower_body);
    hide(spec_exec_inst);
    let body = seq![
        KernelStmt::Inst {
            site_id: 0,
            inst: KernelInst::MovU32 { dst_r: ex_reg(0), src_u32: ex_imm(0) },
        },
        KernelStmt::Inst {
            site_id: 1,
            inst: KernelInst::CvtU64U32 { dst_rd: ex_rd(0), src_r: ex_reg(0) },
        },
        ex_or_stmt(2, 1, 0, 0x8000000000000003),
        ex_or_stmt(3, 1, 1, 0x8000000000000005),
        ex_or_stmt(4, 0, 1, u64::MAX),
        ex_or_stmt(5, 1, 0, 0),
    ];
    let lines = spec_lower_body(body, 1) + seq![FlatPtxLine::Ret];
    assert(lines =~= seq![
        ex_inst(body[0]->Inst_inst),
        ex_inst(body[1]->Inst_inst),
        ex_inst(body[2]->Inst_inst),
        ex_inst(body[3]->Inst_inst),
        ex_inst(body[4]->Inst_inst),
        ex_inst(body[5]->Inst_inst),
        FlatPtxLine::Ret,
    ]) by {
        reveal_with_fuel(spec_lower_body, 7);
    }
    let ctx = ex_zero_context();
    let s0 = spec_initial_state_for_counts(0, 0, 1, 2, 0, Map::empty());
    let s1 = spec_with_pc(spec_set_r(s0, 0, 0), 1);
    let s2 = spec_with_pc(spec_set_rd(s1, 0, 0), 2);
    assert(spec_step(lines, ctx, s0) == StepOutcome::Next(s1)) by {
        reveal(spec_exec_inst);
    }
    assert(spec_step(lines, ctx, s1) == StepOutcome::Next(s2)) by {
        reveal(spec_exec_inst);
    }

    assert((0u64 | 0x8000000000000003u64) == 0x8000000000000003) by (bit_vector);
    lemma_exec_or_b64_imm(ctx, s2, ex_rd(1), ex_rd(0), 0, 0x8000000000000003);
    let s3 = spec_with_pc(spec_set_rd(s2, 1, 0x8000000000000003), 3);
    assert(spec_step(lines, ctx, s2) == StepOutcome::Next(s3));
    assert(spec_step_mem_event(lines, ctx, s2, 2) == None);

    assert((0x8000000000000003u64 | 0x8000000000000005u64) == 0x8000000000000007) by (bit_vector);
    lemma_exec_or_b64_imm(ctx, s3, ex_rd(1), ex_rd(1), 0x8000000000000003, 0x8000000000000005);
    let s4 = spec_with_pc(spec_set_rd(s3, 1, 0x8000000000000007), 4);
    assert(spec_step(lines, ctx, s3) == StepOutcome::Next(s4));
    assert(spec_step_mem_event(lines, ctx, s3, 3) == None);

    assert((0x8000000000000007u64 | u64::MAX) == u64::MAX) by (bit_vector);
    lemma_exec_or_b64_imm(ctx, s4, ex_rd(0), ex_rd(1), 0x8000000000000007, u64::MAX);
    let s5 = spec_with_pc(spec_set_rd(s4, 0, u64::MAX as int), 5);
    assert(spec_step(lines, ctx, s4) == StepOutcome::Next(s5));
    assert((u64::MAX | 0u64) == u64::MAX) by (bit_vector);
    lemma_exec_or_b64_imm(ctx, s5, ex_rd(1), ex_rd(0), u64::MAX, 0);
    let s6 = spec_with_pc(spec_set_rd(s5, 1, u64::MAX as int), 6);
    assert(spec_step(lines, ctx, s5) == StepOutcome::Next(s6));
    assert(spec_step(lines, ctx, s6) == StepOutcome::Terminated(s6));
}

proof fn example_or_b64_faults() {
    reveal_with_fuel(spec_lower_body, 2);
    let ctx = ex_zero_context();
    let s = spec_initial_state_for_counts(0, 0, 0, 1, 0, Map::empty());
    let uninit = spec_lower_body(seq![ex_or_stmt(0, 0, 0, u64::MAX)], 1);
    assert(spec_step(uninit, ctx, s) == StepOutcome::Faulted(
        s,
        StepFault::UninitializedRegister { bank: RegisterBank::R64, id: 0 },
    ));
    let bad_src = spec_lower_body(seq![ex_or_stmt(0, 0, 1, 0)], 1);
    assert(spec_step(bad_src, ctx, s) == StepOutcome::Faulted(
        s,
        StepFault::OperandOutOfRange { bank: RegisterBank::R64, id: 1 },
    ));
    // Destination validity takes precedence over an uninitialized source.
    let bad_dst = spec_lower_body(seq![ex_or_stmt(0, 2, 0, 0)], 1);
    assert(spec_step(bad_dst, ctx, s) == StepOutcome::Faulted(
        s,
        StepFault::OperandOutOfRange { bank: RegisterBank::R64, id: 2 },
    ));
}

/// Store writes four little-endian bytes and initializes exactly those byte addresses.
proof fn example_store_little_endian() {
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(0), val_f: ex_f(0) }),
    ];
    let ctx = ex_zero_context();
    let s0 = ex_state(
        0,
        Seq::empty(),
        seq![Some(4)],
        seq![Some(4)],
        seq![Some(0x11223344)],
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    broadcast use vstd::map::group_map_lemmas;

    assert(s1.pc == 1);
    assert(s1.mem.dom().contains(4) && s1.mem[4] == 0x44);
    assert(s1.mem.dom().contains(5) && s1.mem[5] == 0x33);
    assert(s1.mem.dom().contains(6) && s1.mem[6] == 0x22);
    assert(s1.mem.dom().contains(7) && s1.mem[7] == 0x11);
    assert(!s1.mem.dom().contains(3) && !s1.mem.dom().contains(8));
    assert(s1.f[0] == Some(0x11223344) && s1.rd[0] == Some(4));
}

/// Load reads four initialized little-endian bytes into the F32 register bits.
proof fn example_load_little_endian() {
    reveal_with_fuel(spec_first_uninit_byte, 6);
    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::LdGlobalF32 { dst_f: ex_f(0), addr_rd: ex_rd(0) }),
    ];
    let ctx = ex_zero_context();
    let mem = Map::empty().insert(4, 0x44).insert(5, 0x33).insert(6, 0x22).insert(7, 0x11);
    let s0 = ex_state(0, Seq::empty(), seq![Some(4)], seq![Some(4)], seq![None], mem);
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.pc == 1 && s1.f[0] == Some(0x11223344));
    assert(s1.mem =~= s0.mem);
}

/// F32 bit moves and selection: true selects `a`, false selects `b`.
proof fn example_f32_move_and_select() {
    let sel_lines: Seq<FlatPtxLine> = seq![
        ex_inst(
            KernelInst::SelpF32 {
                dst_f: ex_f(0),
                a_f32: F32Operand::Bits { bits: 0x3f800000 },
                b_f: ex_f(1),
                pred: ex_pred(0),
            },
        ),
    ];
    let ctx = ex_zero_context();
    let s_false = ex_state(
        0,
        seq![Some(false)],
        Seq::empty(),
        Seq::empty(),
        seq![None, Some(0x11223344)],
        Map::empty(),
    );
    assert(spec_is_next(sel_lines, ctx, s_false));
    let s1 = spec_next_state(sel_lines, ctx, s_false);
    assert(s1.f[0] == Some(0x11223344));
    let s_true = ex_state(
        0,
        seq![Some(true)],
        Seq::empty(),
        Seq::empty(),
        seq![None, Some(0x11223344)],
        Map::empty(),
    );
    assert(spec_is_next(sel_lines, ctx, s_true));
    let s2 = spec_next_state(sel_lines, ctx, s_true);
    assert(s2.f[0] == Some(0x3f800000));
    let mov_lines: Seq<FlatPtxLine> = seq![
        ex_inst(
            KernelInst::MovF32 { dst_f: ex_f(0), src_f32: F32Operand::Bits { bits: 0x3f800000 } },
        ),
    ];
    assert(spec_is_next(mov_lines, ctx, s_false));
    let s3 = spec_next_state(mov_lines, ctx, s_false);
    assert(s3.f[0] == Some(0x3f800000));
}

/// Explicit negative examples: operand range and uninitialized register/predicate reads.
proof fn example_operand_faults() {
    reveal_with_fuel(spec_find_label_from, 3);
    let ctx = ex_zero_context();
    let s0 = spec_initial_state_for_counts(1, 0, 2, 1, 1, Map::empty());

    let bad_src: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::AddU32 { dst_r: ex_reg(0), lhs_r: ex_reg(5), rhs_u32: ex_imm(1) }),
    ];
    assert(spec_fault_is(
        bad_src,
        ctx,
        s0,
        StepFault::OperandOutOfRange { bank: RegisterBank::R32, id: 5 },
    ));

    let bad_dst: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::MovU32 { dst_r: ex_reg(3), src_u32: ex_imm(7) }),
    ];
    assert(spec_fault_is(
        bad_dst,
        ctx,
        s0,
        StepFault::OperandOutOfRange { bank: RegisterBank::R32, id: 3 },
    ));

    let uninit_reg: Seq<FlatPtxLine> = seq![
        ex_inst(
            KernelInst::MovU32 { dst_r: ex_reg(1), src_u32: U32Operand::Reg { reg: ex_reg(0) } },
        ),
    ];
    assert(spec_fault_is(
        uninit_reg,
        ctx,
        s0,
        StepFault::UninitializedRegister { bank: RegisterBank::R32, id: 0 },
    ));

    let uninit_pred: Seq<FlatPtxLine> = seq![
        FlatPtxLine::BranchIf { pred: ex_pred(0), negated: false, target_label: 0 },
        FlatPtxLine::Label { id: 0 },
    ];
    assert(spec_fault_is(
        uninit_pred,
        ctx,
        s0,
        StepFault::UninitializedRegister { bank: RegisterBank::Pred, id: 0 },
    ));
}

/// Explicit negative examples: missing parameter, unsupported instruction, missing label.
proof fn example_binding_and_unsupported_faults() {
    reveal_with_fuel(spec_find_label_from, 3);
    let ctx = ex_zero_context();
    let s0 = spec_initial_state_for_counts(1, 0, 2, 1, 1, Map::empty());

    let unbound: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::LoadParamU32 { dst_r: ex_reg(0), param_id: 9 }),
    ];
    assert(spec_fault_is(unbound, ctx, s0, StepFault::UnboundParam { param_id: 9 }));

    let unsupported: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::Ex2ApproxF32 { dst_f: ex_f(0), src_f: ex_f(0), ftz: false }),
    ];
    assert(spec_fault_is(unsupported, ctx, s0, StepFault::UnsupportedInstruction));
    let rcp = KernelInst::RcpApproxFtzF32 { dst_f: ex_f(0), src_f: ex_f(0) };
    reveal(scalar::spec_scalar_result);
    assert(spec_fault_is(
        seq![ex_inst(rcp)],
        ctx,
        s0,
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 },
    ));

    let bad_branch: Seq<FlatPtxLine> = seq![FlatPtxLine::Branch { target_label: 99 }];
    assert(spec_fault_is(bad_branch, ctx, s0, StepFault::MissingLabel { target_label: 99 }));
}

/// Explicit negative examples: PC out of bounds, uninitialized reads, misalignment, and
/// address range faults.
proof fn example_memory_and_pc_faults() {
    reveal_with_fuel(spec_first_uninit_byte, 6);
    let ctx = ex_zero_context();
    let load_line: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::LdGlobalF32 { dst_f: ex_f(0), addr_rd: ex_rd(0) }),
    ];
    let empty_mem = ex_state(
        0,
        Seq::empty(),
        Seq::empty(),
        seq![Some(4)],
        seq![None],
        Map::empty(),
    );
    assert(spec_fault_is(load_line, ctx, empty_mem, StepFault::UninitializedRead { addr: 4 }));

    let partial_mem = ex_state(
        0,
        Seq::empty(),
        Seq::empty(),
        seq![Some(4)],
        seq![None],
        Map::empty().insert(4, 1).insert(5, 2).insert(6, 3),
    );
    assert(spec_fault_is(load_line, ctx, partial_mem, StepFault::UninitializedRead { addr: 7 }));

    let misaligned = ex_state(
        0,
        Seq::empty(),
        Seq::empty(),
        seq![Some(6)],
        seq![None],
        Map::empty(),
    );
    assert(spec_fault_is(
        load_line,
        ctx,
        misaligned,
        StepFault::MisalignedAccess { addr: 6, align_bytes: 4 },
    ));

    // This address fits rd and is also misaligned. It is the transfer end,
    // not the register value, that exceeds the address space.
    let out_of_range = ex_state(
        0,
        Seq::empty(),
        Seq::empty(),
        seq![Some(18446744073709551615)],
        seq![None],
        Map::empty(),
    );
    assert(spec_fault_is(
        load_line,
        ctx,
        out_of_range,
        StepFault::AddressOutOfRange { addr: 18446744073709551615, width_bytes: 4 },
    ));

    let end_lines: Seq<FlatPtxLine> = seq![FlatPtxLine::Ret];
    let past_end = ex_state(
        1,
        Seq::empty(),
        Seq::empty(),
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_fault_is(end_lines, ctx, past_end, StepFault::PcOutOfBounds));
}

/// A missing branch target faults even when the predicate would skip the branch.
proof fn example_branch_if_missing_label_faults() {
    reveal_with_fuel(spec_find_label_from, 3);
    let ctx = ex_zero_context();
    let lines: Seq<FlatPtxLine> = seq![
        FlatPtxLine::BranchIf { pred: ex_pred(0), negated: false, target_label: 7 },
    ];
    let s = ex_state(0, seq![Some(false)], Seq::empty(), Seq::empty(), Seq::empty(), Map::empty());
    assert(spec_fault_is(lines, ctx, s, StepFault::MissingLabel { target_label: 7 }));
}

/// Both select instructions use predicate-first fault precedence as documented.
proof fn example_selp_predicate_precedence() {
    let ctx = ex_zero_context();
    let selp32: Seq<FlatPtxLine> = seq![
        ex_inst(
            KernelInst::SelpU32 {
                dst_r: ex_reg(0),
                a_u32: U32Operand::Reg { reg: ex_reg(5) },
                b_u32: ex_imm(0),
                pred: ex_pred(0),
            },
        ),
    ];
    let s_pred_uninit = ex_state(
        0,
        seq![None],
        seq![None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_fault_is(
        selp32,
        ctx,
        s_pred_uninit,
        StepFault::UninitializedRegister { bank: RegisterBank::Pred, id: 0 },
    ));
    let s_pred_true = ex_state(
        0,
        seq![Some(true)],
        seq![None],
        Seq::empty(),
        Seq::empty(),
        Map::empty(),
    );
    assert(spec_fault_is(
        selp32,
        ctx,
        s_pred_true,
        StepFault::OperandOutOfRange { bank: RegisterBank::R32, id: 5 },
    ));

    let selpf32: Seq<FlatPtxLine> = seq![
        ex_inst(
            KernelInst::SelpF32 {
                dst_f: ex_f(0),
                a_f32: F32Operand::Reg { reg: ex_f(5) },
                b_f: ex_f(0),
                pred: ex_pred(0),
            },
        ),
    ];
    let s_f_pred_uninit = ex_state(
        0,
        seq![None],
        Seq::empty(),
        Seq::empty(),
        seq![None],
        Map::empty(),
    );
    assert(spec_fault_is(
        selpf32,
        ctx,
        s_f_pred_uninit,
        StepFault::UninitializedRegister { bank: RegisterBank::Pred, id: 0 },
    ));
    // False would select f[0], itself uninitialized. The out-of-range f[5]
    // still wins because the first data operand is checked even when unused.
    let s_f_pred_false = ex_state(
        0,
        seq![Some(false)],
        Seq::empty(),
        Seq::empty(),
        seq![None],
        Map::empty(),
    );
    assert(spec_fault_is(
        selpf32,
        ctx,
        s_f_pred_false,
        StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: 5 },
    ));
}

/// A same-value write would matter even at a protected address: the committed
/// trace contains the actual operand address, width and bytes. This example
/// establishes observability, not a protection policy for address 16.
proof fn example_trace_same_value_store_protected() {
    reveal_with_fuel(spec_trace_ends, 2);
    reveal_with_fuel(spec_collect_trace_events_from, 2);
    reveal_with_fuel(spec_bytes_initialized, 5);
    broadcast use vstd::map::group_map_lemmas, vstd::seq::group_seq_lemmas;

    let lines: Seq<FlatPtxLine> = seq![
        ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(0), val_f: ex_f(0) }),
        FlatPtxLine::Ret,
    ];
    let ctx = ex_zero_context();
    let mem0 = Map::empty().insert(16, 0x44).insert(17, 0x33).insert(18, 0x22).insert(19, 0x11);
    let s0 = ex_state(0, Seq::empty(), Seq::empty(), seq![Some(16)], seq![Some(0x11223344)], mem0);
    assert(mem0.dom().contains(16) && mem0.dom().contains(17));
    assert(mem0.dom().contains(18) && mem0.dom().contains(19));
    assert(mem0[16] == 0x44 && mem0[17] == 0x33);
    assert(mem0[18] == 0x22 && mem0[19] == 0x11);
    assert(spec_mem_well_formed(mem0)) by {
        assert forall|k: int| #[trigger] mem0.dom().contains(k) implies 0 <= k && k
            < 18446744073709551616 && 0 <= mem0[k] && mem0[k] < 256 by {
            assert(k == 16 || k == 17 || k == 18 || k == 19);
        }
    }
    assert(spec_bytes_initialized(mem0, 16, 4));
    assert(spec_u32_le_bytes(0x11223344) =~= spec_mem_bytes_le(mem0, 16));
    assert(spec_current_rd(s0, ex_rd(0)) == Ok(16));
    assert(spec_current_f(s0, ex_f(0)) == Ok(0x11223344));

    lemma_same_value_store_observable(lines, ctx, s0, 0, ex_rd(0), ex_f(0), 16, 0x11223344);
    assert(spec_is_next(lines, ctx, s0));
    let s1 = spec_next_state(lines, ctx, s0);
    assert(s1.pc == 1);
    assert(s1.mem =~= s0.mem);
    assert(s1.mem[16] == 0x44 && s1.mem[17] == 0x33 && s1.mem[18] == 0x22 && s1.mem[19] == 0x11);
    assert(spec_is_terminated(lines, ctx, s1));
    assert(spec_trace_ends(lines, ctx, s0, 1, StepOutcome::Terminated(s1)));

    let events: Seq<MemoryEvent> = seq![
        MemoryEvent {
            step_index: 0,
            pc: 0,
            is_write: true,
            addr: 16,
            width: 4,
            bytes: seq![0x44, 0x33, 0x22, 0x11],
        },
    ];
    assert(spec_step_mem_event(lines, ctx, s0, 0) == Some(events[0]));
    assert(spec_collect_trace_events(lines, ctx, s0, 1) =~= events);
    lemma_trace_ends_with_outcome_fn(lines, ctx, s0, 1, StepOutcome::Terminated(s1));
    assert(spec_trace_events(lines, ctx, s0, 1, events));
    assert(!spec_trace_events(lines, ctx, s0, 1, Seq::empty()));
    assert(!spec_trace_events(lines, ctx, s0, 0, Seq::empty()));
    assert(events.len() == 1);
    assert(events[0].is_write && events[0].addr == 16 && events[0].width == 4);
    assert(events[0].bytes =~= spec_mem_bytes_le(s0.mem, 16));
    assert(events[0].bytes =~= seq![0x44, 0x33, 0x22, 0x11]);
}

// Compare the next two proofs: both executions return after two Next steps.
// One spends the second step on a label, the other on a store. Neither the
// length nor the presence of a store in the program determines its effects.
spec fn ex_guarded_store() -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::BranchIf { pred: ex_pred(0), negated: false, target_label: 3 },
        ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(0), val_f: ex_f(0) }),
        FlatPtxLine::Ret,
        FlatPtxLine::Label { id: 3 },
        FlatPtxLine::Ret,
    ]
}

/// The taken branch skips the store and reaches Ret without committing a write.
proof fn example_skipped_branch_no_store_event() {
    reveal_with_fuel(spec_find_label_from, 5);
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_collect_trace_events_from, 3);
    let lines = ex_guarded_store();
    assert(spec_branches_well_scoped(lines)) by {
        assert(lines[0] == (FlatPtxLine::BranchIf {
            pred: ex_pred(0),
            negated: false,
            target_label: 3,
        }));
        assert(lines[3] == (FlatPtxLine::Label { id: 3 }));
        assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
            FlatPtxLine::Branch { target_label }
            | FlatPtxLine::BranchIf { target_label, .. } => exists|j: int|
                0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                    id: target_label,
                }),
            _ => true,
        } by {
            if i == 0 {
                assert(lines[3] == (FlatPtxLine::Label { id: 3 }));
            }
        }
    }
    let ctx = ex_zero_context();
    let s_taken = ex_state(
        0,
        seq![Some(true)],
        Seq::empty(),
        seq![Some(4)],
        seq![Some(0x11223344)],
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s_taken));
    let t1 = spec_next_state(lines, ctx, s_taken);
    assert(t1.pc == 3 && t1.mem =~= Map::<int, int>::empty());
    assert(spec_is_next(lines, ctx, t1));
    let t2 = spec_next_state(lines, ctx, t1);
    assert(t2.pc == 4 && t2.mem =~= Map::<int, int>::empty());
    assert(spec_is_terminated(lines, ctx, t2));
    assert(spec_trace_ends(lines, ctx, s_taken, 2, StepOutcome::Terminated(t2)));
    assert(spec_step_mem_event(lines, ctx, s_taken, 0) == None);
    assert(spec_step_mem_event(lines, ctx, t1, 1) == None);
    lemma_trace_ends_with_outcome_fn(lines, ctx, s_taken, 2, StepOutcome::Terminated(t2));
    assert(spec_trace_events(lines, ctx, s_taken, 2, Seq::empty()));
}

/// Changing only the predicate makes the same program execute exactly one store.
proof fn example_fallthrough_store_event() {
    reveal_with_fuel(spec_find_label_from, 5);
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_collect_trace_events_from, 3);
    let lines = ex_guarded_store();
    let ctx = ex_zero_context();
    let s_fall = ex_state(
        0,
        seq![Some(false)],
        Seq::empty(),
        seq![Some(4)],
        seq![Some(0x11223344)],
        Map::empty(),
    );
    assert(spec_is_next(lines, ctx, s_fall));
    let f1 = spec_next_state(lines, ctx, s_fall);
    assert(f1.pc == 1);
    assert(spec_is_next(lines, ctx, f1));
    let f2 = spec_next_state(lines, ctx, f1);
    assert(f2.pc == 2);
    assert(f2.mem.dom().contains(4) && f2.mem[4] == 0x44);
    assert(f2.mem.dom().contains(7) && f2.mem[7] == 0x11);
    assert(spec_is_terminated(lines, ctx, f2));
    assert(spec_trace_ends(lines, ctx, s_fall, 2, StepOutcome::Terminated(f2)));
    let fall_events: Seq<MemoryEvent> = seq![
        MemoryEvent {
            step_index: 1,
            pc: 1,
            is_write: true,
            addr: 4,
            width: 4,
            bytes: seq![0x44, 0x33, 0x22, 0x11],
        },
    ];
    assert(spec_step_mem_event(lines, ctx, s_fall, 0) == None);
    assert(spec_step_mem_event(lines, ctx, f1, 1) == Some(fall_events[0]));
    lemma_trace_ends_with_outcome_fn(lines, ctx, s_fall, 2, StepOutcome::Terminated(f2));
    assert(spec_trace_events(lines, ctx, s_fall, 2, fall_events));
    assert(fall_events.len() == 1);
    assert(fall_events[0].is_write && fall_events[0].addr == 4);
}

// Trace reconstruction needs no byte-map expansion. Keep the two successful
// transitions, rejected third operation and their exact event order together.
proof fn lemma_events_before_fault(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    u: ThreadState,
    f: StepFault,
    load: MemoryEvent,
    store: MemoryEvent,
)
    requires
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        spec_step(lines, ctx, t) == StepOutcome::Next(u),
        spec_step(lines, ctx, u) == StepOutcome::Faulted(u, f),
        spec_step_mem_event(lines, ctx, s, 0) == Some(load),
        spec_step_mem_event(lines, ctx, t, 1) == Some(store),
        !load.is_write,
        store.is_write,
    ensures
        spec_trace_ends(lines, ctx, s, 2, StepOutcome::Faulted(u, f)),
        spec_step_mem_event(lines, ctx, u, 2) is None,
        spec_collect_trace_events(lines, ctx, s, 2) == seq![load, store],
        spec_trace_events(lines, ctx, s, 2, seq![load, store]),
        !spec_trace_events(lines, ctx, s, 2, seq![store, load]),
        !spec_trace_events(lines, ctx, s, 2, seq![load]),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_collect_trace_events_from, 3);
    lemma_faulted_step_no_event(lines, ctx, u, 2);
    let outcome = StepOutcome::Faulted(u, f);
    assert(spec_trace_ends(lines, ctx, s, 2, outcome));
    lemma_trace_ends_events_adequate_unique(lines, ctx, s, 2, outcome);
    assert(spec_collect_trace_events(lines, ctx, s, 2) =~= seq![load, store]);
}

// Keep the first read independent of writes to the destination image.
proof fn lemma_load_before_store(lines: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState)
    requires
        lines.len() == 3,
        lines[0] == ex_inst(KernelInst::LdGlobalF32 { dst_f: ex_f(1), addr_rd: ex_rd(0) }),
        s.pc == 0,
        s.f.len() == 2,
        spec_current_rd(s, ex_rd(0)) == Ok(4int),
        s.mem.get(4) == Some(0x44int),
        s.mem.get(5) == Some(0x33int),
        s.mem.get(6) == Some(0x22int),
        s.mem.get(7) == Some(0x11int),
    ensures
        spec_is_next(lines, ctx, s),
        spec_step_mem_event(lines, ctx, s, 0) == Some(
            MemoryEvent {
                step_index: 0,
                pc: 0,
                is_write: false,
                addr: 4,
                width: 4,
                bytes: seq![0x44int, 0x33, 0x22, 0x11],
            },
        ),
        ({
            let t = spec_next_state(lines, ctx, s);
            &&& t.pc == 1 && t.rd == s.rd && t.f.len() == 2 && t.f[1] == Some(0x11223344int)
        }),
{
    reveal_with_fuel(spec_first_uninit_byte, 5);
}

// The faulting suffix depends only on the two resolved addresses and the
// loaded register. It must not re-expand the initial sparse byte map when
// establishing a store frame or the later alignment fault.
proof fn lemma_store_then_fault(lines: Seq<FlatPtxLine>, ctx: ThreadContext, t: ThreadState)
    requires
        lines.len() == 3,
        lines[1] == ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(1), val_f: ex_f(1) }),
        lines[2] == ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(2), val_f: ex_f(1) }),
        t.pc == 1,
        spec_current_f(t, ex_f(1)) == Ok(0x11223344int),
        spec_current_rd(t, ex_rd(1)) == Ok(16int),
        spec_current_rd(t, ex_rd(2)) == Ok(6int),
    ensures
        spec_is_next(lines, ctx, t),
        spec_step_mem_event(lines, ctx, t, 1) == Some(
            MemoryEvent {
                step_index: 1,
                pc: 1,
                is_write: true,
                addr: 16,
                width: 4,
                bytes: seq![0x44int, 0x33, 0x22, 0x11],
            },
        ),
        ({
            let u = spec_next_state(lines, ctx, t);
            &&& u.pc == 2 && u.mem[16] == 0x44 && u.mem[19] == 0x11
            &&& spec_step(lines, ctx, u) == StepOutcome::Faulted(
                u,
                StepFault::MisalignedAccess { addr: 6, align_bytes: 4 },
            )
        }),
{
    let u = spec_next_state(lines, ctx, t);
    assert(u.rd == t.rd && u.f == t.f);
}

/// Earlier events survive a later fault. The load supplies the store value, and
/// the first store uses a different address register than the load and failed store.
proof fn example_load_store_before_fault() {
    hide(spec_step);
    hide(spec_step_mem_event);
    let ctx = ex_zero_context();
    let lines = seq![
        ex_inst(KernelInst::LdGlobalF32 { dst_f: ex_f(1), addr_rd: ex_rd(0) }),
        ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(1), val_f: ex_f(1) }),
        ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(2), val_f: ex_f(1) }),
    ];
    let mem = Map::empty().insert(4, 0x44).insert(5, 0x33).insert(6, 0x22).insert(7, 0x11);
    let s = ex_state(
        0,
        Seq::empty(),
        Seq::empty(),
        seq![Some(4), Some(16), Some(6)],
        seq![Some(0), None],
        mem,
    );
    lemma_load_before_store(lines, ctx, s);
    assert(spec_is_next(lines, ctx, s));
    let t = spec_next_state(lines, ctx, s);
    assert(t.pc == 1 && t.f[1] == Some(0x11223344));
    lemma_store_then_fault(lines, ctx, t);
    assert(spec_is_next(lines, ctx, t));
    let u = spec_next_state(lines, ctx, t);
    assert(u.pc == 2 && u.mem[16] == 0x44 && u.mem[19] == 0x11);
    let outcome = StepOutcome::Faulted(u, StepFault::MisalignedAccess { addr: 6, align_bytes: 4 });
    assert(spec_step(lines, ctx, u) == outcome);
    let bytes: Seq<int> = seq![0x44, 0x33, 0x22, 0x11];
    let load = MemoryEvent { step_index: 0, pc: 0, is_write: false, addr: 4, width: 4, bytes };
    let store = MemoryEvent { step_index: 1, pc: 1, is_write: true, addr: 16, width: 4, bytes };
    assert(spec_step_mem_event(lines, ctx, s, 0) == Some(load));
    assert(spec_step_mem_event(lines, ctx, t, 1) == Some(store));
    lemma_events_before_fault(
        lines,
        ctx,
        s,
        t,
        u,
        StepFault::MisalignedAccess { addr: 6, align_bytes: 4 },
        load,
        store,
    );
}

/// Failed stores preserve the pre-state and contribute no write, including unsupported
/// instructions and invalid source operands.
proof fn example_failed_store_no_committed_write() {
    let ctx = ex_zero_context();
    let lines = seq![ex_inst(KernelInst::StGlobalF32 { addr_rd: ex_rd(0), val_f: ex_f(0) })];
    let mem = Map::empty().insert(4, 0x44).insert(5, 0x33).insert(6, 0x22).insert(7, 0x11);
    let s = ex_state(0, Seq::empty(), Seq::empty(), seq![Some(4)], seq![None], mem);
    let fault = StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 };
    assert(spec_step(lines, ctx, s) == StepOutcome::Faulted(s, fault));
    lemma_faulted_step_no_event(lines, ctx, s, 0);
    assert(spec_trace_ends(lines, ctx, s, 0, StepOutcome::Faulted(s, fault)));
    assert(spec_trace_events(lines, ctx, s, 0, Seq::empty()));

    let unsupported = seq![
        ex_inst(
            KernelInst::StMatrixX4B16 {
                addr_r: ex_reg(0),
                vals_r4: [ex_reg(0), ex_reg(1), ex_reg(2), ex_reg(3)],
                trans: false,
            },
        ),
    ];
    let t = ex_state(
        0,
        Seq::empty(),
        seq![None],
        seq![Some(4)],
        seq![Some(0x11223344)],
        Map::empty(),
    );
    assert(spec_step(unsupported, ctx, t) == StepOutcome::Faulted(
        t,
        StepFault::UnsupportedInstruction,
    ));
    lemma_faulted_step_no_event(unsupported, ctx, t, 0);
    assert(spec_trace_events(unsupported, ctx, t, 0, Seq::empty()));
}

/// A two-line infinite branch loop diverges without any finite trace-ends or trace-events
/// witness, showing that fault, termination, and divergence stay distinct.
proof fn example_divergence_no_trace_witness() {
    reveal_with_fuel(spec_find_label_from, 5);
    let lines: Seq<FlatPtxLine> = seq![
        FlatPtxLine::Label { id: 0 },
        FlatPtxLine::Branch { target_label: 0 },
    ];
    let ctx = ex_zero_context();
    let s0 = ex_state(0, seq![Some(true)], Seq::empty(), seq![None], seq![None], Map::empty());
    let s1 = spec_with_pc(s0, 1);
    assert(spec_branches_well_scoped(lines));
    assert(spec_step(lines, ctx, s0) == StepOutcome::Next(s1));
    assert(spec_step(lines, ctx, s1) == StepOutcome::Next(s0));
    assert forall|n: nat, outcome: StepOutcome| !spec_trace_ends(lines, ctx, s0, n, outcome) by {
        lemma_loop2_no_trace_ends(lines, ctx, s0, s1, n, outcome);
    }
    // Although every finite prefix is access-free, even the empty event
    // sequence would require an endpoint. Contrast the fault at length zero
    // in example_failed_store_no_committed_write.
    assert forall|n: nat, events: Seq<MemoryEvent>|
        !spec_trace_events(lines, ctx, s0, n, events) by {
        if spec_trace_events(lines, ctx, s0, n, events) {
            lemma_trace_events_implies_trace_ends(lines, ctx, s0, n, events);
            assert(false);
        }
    }
}

} // verus!
