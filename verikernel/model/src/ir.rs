//! Canonical virtual-register PTX IR shared by the model, encoder and checker.
//!
//! Read from `KernelProgram` down to `KernelStmt` and `KernelInst` for the structured
//! input, or from `VerifiedPtxModule` to `FlatPtxLine` for the lowered body. These
//! types describe syntax. In particular, an instruction can have an encoding in
//! `encoding::spec_encode_inst` but no single-thread step in the supported subset.
//!
//! A handle names a zero-based slot within one thread's typed virtual bank. For
//! example, `%r2` and `%f2` have the same id but name different 32-bit words.
//! Neither type guarantees slot 2 was declared or initialized. The indices are
//! not physical register numbers assigned by an assembler.
use crate::launch::{CmpOp, TargetArch};
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// Typed virtual 32-bit integer/bit register handle (`%rN`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Reg32 {
    pub id: u32,
}

/// Typed virtual 64-bit integer/pointer/descriptor register handle (`%rdN`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Reg64 {
    pub id: u32,
}

/// Typed virtual 32-bit IEEE-754 floating-point register handle (`%fN`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct RegF32 {
    pub id: u32,
}

/// Typed virtual 16-bit bit register handle (`%hN`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Reg16 {
    pub id: u32,
}

/// Typed virtual 1-bit predicate register handle (`%pN`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Pred {
    pub id: u32,
}

/// Hardware thread/CTA special registers read via `mov.u32`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SpecialReg {
    TidX,
    TidY,
    TidZ,
    LaneId,
    CtaIdX,
    CtaIdY,
    CtaIdZ,
    NCtaIdX,
    NCtaIdY,
    NCtaIdZ,
}

/// Target address of a CTA `mbarrier` instruction (static `.shared` symbol or 32-bit address register).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MbarTarget {
    StaticRegion { region_id: u32 },
    AddrReg { addr: Reg32 },
}

/// Phase parity operand for `mbarrier.try_wait.parity`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ParityOperand {
    Imm { val: u32 },
    Reg { reg: Reg32 },
}

/// 32-bit integer operand (register or unsigned immediate).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum U32Operand {
    Reg { reg: Reg32 },
    Imm { val: u32 },
}

/// Exact source of a rounded instruction immediate. Its argument is part of the program.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Constant {
    /// Reciprocal of the positive square root of `n`.
    InvSqrt { n: u32 },
    /// Reciprocal of the natural logarithm of `n`, for `n > 1`.
    InvLog { n: u32 },
}

/// A register, raw IEEE word, or independently checked rounded constant.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum F32Operand {
    Reg { reg: RegF32 },
    Bits { bits: u32 },
    Rounded { value: Constant, bits: u32 },
}

/// Instruction operands and the metadata needed to describe them before encoding.
#[derive(PartialEq, Eq, Debug)]
pub enum KernelInst {
    // --- Parameters, special registers, constants, and shared symbols ---
    // A param_id or region_id selects a launch declaration by id, not by byte
    // offset. For example, LoadParamU64 names the parameter; its runtime value
    // goes in dst_rd. The register id need not match the parameter id.
    LoadParamU32 { dst_r: Reg32, param_id: u32 },
    LoadParamU64 { dst_rd: Reg64, param_id: u32 },
    LoadParamTensorMap { dst_rd: Reg64, param_id: u32 },
    ReadSpecial { dst_r: Reg32, reg: SpecialReg },
    MovU32 { dst_r: Reg32, src_u32: U32Operand },
    MovF32 { dst_f: RegF32, src_f32: F32Operand },
    SmemBase { dst_r: Reg32, region_id: u32 },
    // --- Integer and bit-manipulation arithmetic ---
    AddU32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand },
    SubU32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand },
    MulLoU32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand },
    MadLoU32 { dst_r: Reg32, a_r: Reg32, b_u32: U32Operand, c_r: Reg32 },
    MinU32 { dst_r: Reg32, lhs_r: Reg32, rhs_r: Reg32 },
    ShlB32 { dst_r: Reg32, src_r: Reg32, shift: u32 },
    ShrU32 { dst_r: Reg32, src_r: Reg32, shift: u32 },
    AndB32 { dst_r: Reg32, src_r: Reg32, mask: u32 },
    XorB32 { dst_r: Reg32, lhs_r: Reg32, rhs_u32: U32Operand },
    SelpU32 { dst_r: Reg32, a_u32: U32Operand, b_u32: U32Operand, pred: Pred },
    CvtU64U32 { dst_rd: Reg64, src_r: Reg32 },
    OrB64Imm { dst_rd: Reg64, src_rd: Reg64, imm64: u64 },
    AddU64 { dst_rd: Reg64, lhs_rd: Reg64, rhs_rd: Reg64 },
    AddU64Imm { dst_rd: Reg64, lhs_rd: Reg64, imm64: u64 },
    MulWideU32 { dst_rd: Reg64, lhs_r: Reg32, rhs_u32: U32Operand },
    // --- Predicates ---
    SetpU32 { dst_p: Pred, op: CmpOp, lhs_r: Reg32, rhs_u32: U32Operand },
    // --- Floating-point, SFU, conversion, and warp shuffle ---
    // Rn denotes an explicit .rn qualifier. A MulRnF32 followed by AddRnF32
    // has two rounding points; FmaRnF32 has one. An unqualified multiply/add
    // pair cannot be imported as separately rounded on the basis of its types.
    AddRnF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f32: F32Operand },
    SubRnF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f: RegF32 },
    MulRnF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f32: F32Operand },
    FmaRnF32 { dst_f: RegF32, a_f: RegF32, b_f: RegF32, c_f: RegF32 },
    MaxF32 { dst_f: RegF32, lhs_f: RegF32, rhs_f: RegF32 },
    SelpF32 { dst_f: RegF32, a_f32: F32Operand, b_f: RegF32, pred: Pred },
    Ex2ApproxF32 { dst_f: RegF32, src_f: RegF32, ftz: bool },
    RcpApproxFtzF32 { dst_f: RegF32, src_f: RegF32 },
    RsqrtApproxFtzF32 { dst_f: RegF32, src_f: RegF32 },
    CvtRnBf16x2F32 { dst_r: Reg32, hi_f: RegF32, lo_f: RegF32 },
    ShflSyncBflyF32 { dst_f: RegF32, src_f: RegF32, offset: u32, clamp: u32, membermask: u32 },
    // --- Global and matrix load/store ---
    LdGlobalF32 { dst_f: RegF32, addr_rd: Reg64 },
    StGlobalF32 { addr_rd: Reg64, val_f: RegF32 },
    // tmp_h is a real operand in the emitted load/convert or convert/store
    // pair. Counting only the F32 value and address misses a register use.
    LdGlobalBf16ToF32 { dst_f: RegF32, tmp_h: Reg16, addr_rd: Reg64 },
    StGlobalF32AsBf16 { addr_rd: Reg64, tmp_h: Reg16, val_f: RegF32 },
    // Integer words use the aligned little-endian transfer of F32 words; the
    // 64-bit load also reads peer base addresses from a pointer table.
    LdGlobalU32 { dst_r: Reg32, addr_rd: Reg64 },
    StGlobalU32 { addr_rd: Reg64, val_r: Reg32 },
    LdGlobalU64 { dst_rd: Reg64, addr_rd: Reg64 },
    // System-scope acquire load and release store of one mailbox word. Each
    // is a single access: neither polls, retries nor waits for a value.
    LdAcquireSysGlobalU32 { dst_r: Reg32, addr_rd: Reg64 },
    StReleaseSysGlobalU32 { addr_rd: Reg64, val_r: Reg32 },
    LdMatrixX4B16 { dst_r4: [Reg32; 4], addr_r: Reg32, trans: bool },
    StMatrixX4B16 { addr_r: Reg32, vals_r4: [Reg32; 4], trans: bool },
    // --- TMA bulk async and proxy fences ---
    // map_id is declaration metadata for rank checking. The PTX address
    // operand uses desc_rd and the ordered coordinate registers, not map_id.
    // Matching the rank does not establish what descriptor desc_rd holds.
    TmaLoadG2S {
        map_id: u32,
        desc_rd: Reg64,
        dst_smem: Reg32,
        coords: Arc<Vec<Reg32>>,
        mbar: MbarTarget,
    },
    TmaStoreS2G { map_id: u32, desc_rd: Reg64, coords: Arc<Vec<Reg32>>, src_smem: Reg32 },
    BulkCommitGroup,
    BulkWaitGroup { max_pending: u32, read_only: bool },
    FenceProxyAsyncSharedCta,
    // --- Barriers, mbarriers, and dynamic register budget ---
    BarSync,
    MbarrierInit { target: MbarTarget, expected_arrivals: u32 },
    FenceMbarrierInitReleaseCluster,
    MbarrierArriveExpectTx { target: MbarTarget, tx_bytes: u32 },
    MbarrierArrive { target: MbarTarget },
    MbarrierWaitParity { target: MbarTarget, parity: ParityOperand, pred: Pred },
    SetMaxNReg { regs: u32, is_inc: bool },
    // --- Tensor Core MMA (Blackwell/Hopper warp `mma.sync` and Hopper `wgmma.mma_async`) ---
    // Arrays list operand positions within each lane, not consecutive ids.
    // A and B pack two BF16 words per Reg32; C and D use one F32 per slot.
    // fragments::mma_operands imposes distinct D ids but permits C/D overlap.
    MmaSyncBf16M16N8K16 {
        d_f4: [RegF32; 4],
        a_r4: [Reg32; 4],
        b_r2: [Reg32; 2],
        c_f4: [RegF32; 4],
    },
    WgmmaFence,
    WgmmaMmaAsyncSsBf16 {
        d_regs: Arc<Vec<RegF32>>,
        desc_a: Reg64,
        desc_b: Reg64,
        n_dim: u32,
        scale_d: bool,
        trans_a: bool,
        trans_b: bool,
    },
    WgmmaMmaAsyncRsBf16 {
        d_regs: Arc<Vec<RegF32>>,
        a_r4: [Reg32; 4],
        desc_b: Reg64,
        n_dim: u32,
        scale_d: bool,
        trans_b: bool,
    },
    WgmmaCommitGroup,
    WgmmaWaitGroup { max_pending: u32 },
}

// site_id identifies a source site, not a branch target or a dynamic visit.
// Lowering ignores it and allocates labels from the shape of the tree. A single
// statement can expand to several flat lines and be visited many times.
/// Structured reducible control-flow statement tree (irreducible CFGs are unrepresentable).
#[derive(PartialEq, Eq, Debug)]
pub enum KernelStmt {
    Inst { site_id: u32, inst: KernelInst },
    If { site_id: u32, cond: Pred, then_body: Vec<KernelStmt>, else_body: Vec<KernelStmt> },
    /// Canonical counted loop `while (iv < limit) { body; iv += step; }` using `cond_pred`.
    WhileLtU32 {
        site_id: u32,
        iv: Reg32,
        limit: Reg32,
        step: u32,
        cond_pred: Pred,
        // These annotations neither initialize registers nor save them across
        // the back edge. satisfaction::loop_registers_valid checks their ids
        // separately from the operands used by the comparison and increment.
        loop_state_u32: Vec<Reg32>,
        loop_state_f32: Vec<RegF32>,
        body: Vec<KernelStmt>,
    },
}

/// BF16 m64nNk16 has N/2 F32 accumulators per thread. The PTX ISA
/// permits all multiples of eight through 256, including e.g. N=24.
pub open spec fn spec_wgmma_bf16_width(n: int) -> bool {
    8 <= n <= 256 && n % 8 == 0
}

pub open spec fn spec_wgmma_bf16_shape(n: u32, slots: nat) -> bool {
    spec_wgmma_bf16_width(n as int) && slots == n / 2
}

/// A wait may leave at most seven of the eight committed groups pending.
pub const WGMMA_MAX_PENDING: u32 = 7;

/// Static WGMMA constraints apply before execution, including instructions
/// in untaken arms and zero-trip loops. They do not establish participation.
pub open spec fn wgmma_qualified(inst: KernelInst) -> bool {
    match inst {
        KernelInst::WgmmaWaitGroup { max_pending } => max_pending <= WGMMA_MAX_PENDING,
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => spec_wgmma_bf16_shape(
            n_dim,
            d_regs@.len(),
        ),
        _ => true,
    }
}

/// Per-bank declaration counts and structured body. The entry name, target,
/// parameters and optional register limit come from `CoreLaunch` instead.
#[derive(PartialEq, Eq, Debug)]
pub struct KernelProgram {
    pub reg_p_count: u32,
    pub reg_h_count: u32,
    pub reg_r_count: u32,
    pub reg_rd_count: u32,
    pub reg_f_count: u32,
    pub body: Vec<KernelStmt>,
}

/// Per-bank ceiling only. A count of N declares ids 0 through N-1, not N.
/// The combined word budget in `satisfaction::kernel_program_valid` is separate.
pub open spec fn spec_reg_counts_valid(p: &KernelProgram) -> bool {
    p.reg_p_count <= 4096 && p.reg_h_count <= 4096 && p.reg_r_count <= 4096 && p.reg_rd_count
        <= 4096 && p.reg_f_count <= 4096
}

// A PC indexes the flat lines, including labels. A taken branch lands on the
// label itself; operational::spec_step then advances past it. The label id
// is a lookup key, not that PC or an offset into the encoded text.
/// Flat canonical PTX statement emitted by structured lowering.
#[derive(PartialEq, Eq, Debug)]
pub enum FlatPtxLine {
    Label { id: u32 },
    Inst { inst: KernelInst },
    Branch { target_label: u32 },
    BranchIf { pred: Pred, negated: bool, target_label: u32 },
    Ret,
}

// The data is constructible directly. Despite the type name, a caller needs
// machine::spec_ast_refines_program to relate it to a particular input pair.
/// Complete lowered flat PTX module before canonical ASCII byte encoding.
#[derive(PartialEq, Eq, Debug)]
pub struct VerifiedPtxModule {
    pub target_arch: TargetArch,
    pub entry_name: Vec<u8>,
    pub maxnreg: Option<u32>,
    pub reg_p: u32,
    pub reg_h: u32,
    pub reg_r: u32,
    pub reg_rd: u32,
    pub reg_f: u32,
    pub lines: Vec<FlatPtxLine>,
    // First unused id after allocation from 1. An empty body needs no labels
    // but still lowers at module scope to one Ret, with next_label equal to 1.
    pub next_label: u32,
}

} // verus!
