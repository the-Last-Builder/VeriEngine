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
//! plus `max.f32`, `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32` and
//! `rsqrt.approx.ftz.f32`, use the
//! target's scalar relations. Non-FTZ `ex2` is unsupported. Each successful arithmetic
//! step consumes one dynamic choice, even on a loop revisit. A
//! definite exceptional result and an unsupported numerical case are distinct faults.
//!
//! Global F32 loads and stores transfer four aligned little-endian bytes.
//! `LdGlobalBf16ToF32` and `StGlobalF32AsBf16` transfer two aligned bytes and
//! write the real halfword scratch register. Widening is exact; narrowing
//! consumes one dynamic choice. `word` transfers aligned integer words: four
//! bytes to or from `%r` (including the system-scope acquire load and release
//! store) and eight bytes into `%rd`. The first absent input byte faults. A
//! store initializes every byte it transfers. Other instructions outside this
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
pub mod scalar;
pub mod word;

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
    ) is Some || inst is LdGlobalBf16ToF32 || inst is StGlobalF32AsBf16 || inst is LdGlobalU32
        || inst is StGlobalU32 || inst is LdGlobalU64 || inst is LdAcquireSysGlobalU32
        || inst is StReleaseSysGlobalU32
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
        KernelInst::LdGlobalU32 { .. }
        | KernelInst::StGlobalU32 { .. }
        | KernelInst::LdGlobalU64 { .. }
        | KernelInst::LdAcquireSysGlobalU32 { .. }
        | KernelInst::StReleaseSysGlobalU32 { .. } => match word::spec_exec(s, inst, 0) {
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
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalU32 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::StGlobalU32 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::LdAcquireSysGlobalU32 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::StReleaseSysGlobalU32 { .. } } => word::spec_access(
            line->Inst_inst,
        ),
        _ => None,
    }
}

/// Only the requested bytes participate, even for a load at the address limit.
pub open spec fn spec_access_bytes(mem: Map<int, int>, addr: int, width: nat) -> Seq<int>
    recommends
        width == 2 || width == 4 || width == 8,
{
    if width == 2 {
        seq![mem[addr] % 256, mem[addr + 1] % 256]
    } else if width == 8 {
        word::spec_load_bytes(mem, addr, 8)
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
            FlatPtxLine::Inst { inst: KernelInst::LdGlobalU32 { .. } }
            | FlatPtxLine::Inst { inst: KernelInst::StGlobalU32 { .. } }
            | FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } }
            | FlatPtxLine::Inst { inst: KernelInst::LdAcquireSysGlobalU32 { .. } }
            | FlatPtxLine::Inst {
                inst: KernelInst::StReleaseSysGlobalU32 { .. },
            } => match word::spec_exec(s, lines[s.pc as int]->Inst_inst, step_index) {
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
    &&& (e.width == 2 && e.addr % 2 == 0) || (e.width == 4 && e.addr % 4 == 0) || (e.width == 8
        && e.addr % 8 == 0)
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
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalU32 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::LdAcquireSysGlobalU32 { .. } } => word_event_fields(
            lines,
            ctx,
            s,
            e,
        ),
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
        FlatPtxLine::Inst { inst: KernelInst::StGlobalU32 { .. } }
        | FlatPtxLine::Inst { inst: KernelInst::StReleaseSysGlobalU32 { .. } } => word_event_fields(
            lines,
            ctx,
            s,
            e,
        ),
        _ => false,
    })
}

/// An integer word access commits exactly the state and event of `word::spec_exec`.
pub open spec fn word_event_fields(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    e: MemoryEvent,
) -> bool {
    word::spec_exec(s, lines[s.pc as int]->Inst_inst, e.step_index) matches Ok((t, committed))
        && committed == e && spec_step(lines, ctx, s) == StepOutcome::Next(
        spec_with_pc(t, s.pc + 1),
    )
}

} // verus!
