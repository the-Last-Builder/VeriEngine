//! Bounded F32 checker. Only `verdict::verify` decides a complete submission.
use crate::access::same_bytes;
use crate::operands::{validate_program_regs_and_arch, OperandError};
use crate::profile::hw_profile;
use verikernel_format::emit::{byte_in_range, lower_and_encode_ptx, EmitError};
use verikernel_format::{launch::*, operator::*, program::*, WireError};
use verikernel_model::encoding::*;
use verikernel_model::geometry::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, CoreParamKind, DimExpr};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_check::graph::{domain::*, *};
use verimath_check::numerics::policy::valid_policies;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

pub mod address;
pub mod assembly;
pub mod compare;
pub mod completion;
pub mod coverage;
pub mod disagreement;
pub mod events;
pub mod float;
pub mod gap;
pub mod guidance;
pub mod image;
pub mod ledger;
pub mod memory;
pub mod outputs;
pub mod refutation;
pub mod registers;
pub mod replay;
pub mod rounding;
pub mod spacing;
pub mod truth;
pub mod verdict;

verus! {

/// Locations are zero-based declaration indices or source site IDs. Unsupported
/// features are outside this checker, not counterexamples to the specification.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LowerError {
    UnsupportedDimensions,
    UnsupportedScalars,
    InvalidBlock { axis: usize },
    InvalidGrid { axis: usize },
    UnsupportedBlock { axis: usize },
    UnsupportedGrid { axis: usize },
    UnsupportedSharedMemory,
    UnsupportedTensorMaps,
    SharedMemoryLimit,
    InvalidEntryName,
    ParameterCount,
    ParameterAreaLimit,
    ParameterId { index: usize },
    PointerBinding { index: usize },
    InvalidParameterName { index: usize },
    EntryNameAlias { index: usize },
    ParameterNameAlias { first: usize, second: usize },
    UnsupportedStorage { index: usize },
    UnsupportedRank { index: usize },
    InvalidMaxNReg,
    RegisterBudget { words: u64, limit: u32 },
    UnsupportedControlFlow { site_id: u32 },
    UnsupportedOpcode { site_id: u32 },
    InvalidParameterLoad { site_id: u32, param_id: u32 },
    Operand(OperandError),
    Emit(EmitError),
}

// Stricter than the emitter: no '$', discard operand, or generated label prefix.
fn valid_name(name: &[u8]) -> (ok: bool)
    ensures
        ok == kernel_symbol(name@),
{
    if name.is_empty() || (name.len() == 1 && name[0] == b'_') || (name.len() >= 2 && name[0]
        == b'L' && name[1] == b'_') {
        return false;
    }
    let mut i = 0;
    while i < name.len()
        invariant
            i <= name.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let c = #[trigger] name@[j];
                    b'A' <= c <= b'Z' || b'a' <= c <= b'z' || c == b'_' || (j > 0 && b'0' <= c
                        <= b'9')
                },
        decreases name.len() - i,
    {
        let c = name[i];
        if !(byte_in_range(c, b'A', b'Z') || byte_in_range(c, b'a', b'z') || c == b'_' || (i > 0
            && byte_in_range(c, b'0', b'9'))) {
            return false;
        }
        i += 1;
    }
    true
}

/// Validate extents before multiplication or narrowing. The result bounds
/// work for the entire grid, not just the block of the first thread.
pub(super) fn threads(l: &CoreLaunch) -> (out: Result<u64, LowerError>)
    ensures
        out is Ok <==> grid_geometry(l),
        out is Ok ==> 1 <= out->Ok_0 && out->Ok_0 == grid_threads(l),
{
    let DimExpr::Const { val: count } = l.grid[0] else {
        return Err(LowerError::UnsupportedGrid { axis: 0 });
    };
    if count == 0 || count > 2_147_483_647 {
        return Err(LowerError::InvalidGrid { axis: 0 });
    }
    let b = l.block[0] as u64;
    if b == 0 || b > 1024 {
        return Err(LowerError::InvalidBlock { axis: 0 });
    }
    let mut axis = 1;
    while axis < 3
        invariant
            1 <= axis <= 3,
            forall|j: int|
                1 <= j < axis ==> l.block[j] == 1 && l.grid[j] == (DimExpr::Const { val: 1 }),
        decreases 3 - axis,
    {
        if l.block[axis] != 1 {
            return Err(
                if l.block[axis] == 0 {
                    LowerError::InvalidBlock { axis }
                } else {
                    LowerError::UnsupportedBlock { axis }
                },
            );
        }
        if !matches!(l.grid[axis], DimExpr::Const { val: 1 }) {
            return Err(
                if matches!(l.grid[axis], DimExpr::Const { val: 0 }) {
                    LowerError::InvalidGrid { axis }
                } else {
                    LowerError::UnsupportedGrid { axis }
                },
            );
        }
        axis += 1;
    }
    proof {
        assert(grid_geometry(l));
        lemma_grid_threads(l);
    }
    Ok(count * b)
}

fn check_launch(s: &OpSpec, l: &CoreLaunch, p: &KernelProgram) -> (res: Result<(), LowerError>)
    requires
        grid_geometry(l),
    ensures
        res is Ok ==> f32_abi_valid(s, l),
        res is Ok ==> grid_register_budget(p, l),
        res is Ok ==> spec_launch_hw_bounds_ok(*l, spec_hw_profile(l.target_arch)),
        res is Ok ==> virtual_register_words(p) <= spec_hw_profile(
            l.target_arch,
        ).caps.max_regs_per_thread,
        res is Ok ==> virtual_register_words(p) <= spec_hw_profile(
            l.target_arch,
        ).caps.max_regs_per_cta,
        res is Ok ==> l.maxnreg is Some ==> virtual_register_words(p) <= l.maxnreg->Some_0,
{
    if !s.domain.dims.is_empty() {
        return Err(LowerError::UnsupportedDimensions);
    }
    if !s.domain.scalars.is_empty() {
        return Err(LowerError::UnsupportedScalars);
    }
    if l.static_smem_bytes != 0 || l.dynamic_smem_bytes != 0 || !l.shared_regions.is_empty() {
        return Err(LowerError::UnsupportedSharedMemory);
    }
    if !l.tensor_maps.is_empty() {
        return Err(LowerError::UnsupportedTensorMaps);
    }
    let caps = hw_profile(l.target_arch).caps;
    if l.max_smem_limit > caps.max_smem_bytes {
        return Err(LowerError::SharedMemoryLimit);
    }
    // Count in u64 even for malformed bank declarations. Check before the
    // operand walk so a declaration error cannot masquerade as site zero.

    let words = p.reg_p_count as u64 + p.reg_h_count as u64 + p.reg_r_count as u64 + 2
        * p.reg_rd_count as u64 + p.reg_f_count as u64;
    if words > caps.max_regs_per_thread as u64 {
        return Err(LowerError::RegisterBudget { words, limit: caps.max_regs_per_thread });
    }
    proof {
        // The per-thread limit fits in u32. Bound the product before
        // computing it, independently of the selected target's CTA limit.
        vstd::arithmetic::mul::lemma_mul_inequality(
            words as int,
            u32::MAX as int,
            l.block[0] as int,
        );
    }
    let block_words = words * l.block[0] as u64;
    if block_words > caps.max_regs_per_cta as u64 {
        return Err(LowerError::RegisterBudget { words: block_words, limit: caps.max_regs_per_cta });
    }
    proof {
        vstd::arithmetic::mul::lemma_mul_inequality(1, l.block[0] as int, words as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(l.block[0] as int, words as int);
    }
    if let Some(limit) = l.maxnreg {
        if limit < 24 || limit > caps.max_regs_per_thread || limit % 8 != 0 {
            return Err(LowerError::InvalidMaxNReg);
        }
        if words > limit as u64 {
            return Err(LowerError::RegisterBudget { words, limit });
        }
    }
    if !valid_name(&l.entry_name) {
        return Err(LowerError::InvalidEntryName);
    }
    if l.params.len() != s.domain.buffers.len() {
        return Err(LowerError::ParameterCount);
    }
    if l.params.len() > 32764 / 8 {
        return Err(LowerError::ParameterAreaLimit);
    }
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params.len() == s.domain.buffers.len(),
            8 * l.params.len() <= 32764,
            forall|j: int|
                0 <= j < i ==> {
                    let param = #[trigger] l.params@[j];
                    &&& param.param_id == j && param.kind == (CoreParamKind::Ptr {
                        buf_id: j as u32,
                    })
                    &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
                    &&& s.domain.buffers@[j].dtype == Storage::F32
                    &&& s.domain.buffers@[j].shape@.len() == 1
                },
            forall|j: int, k: int|
                0 <= j < k < i ==> (#[trigger] l.params@[j]).name@ != (
                #[trigger] l.params@[k]).name@,
        decreases l.params.len() - i,
    {
        let param = &l.params[i];
        if param.param_id != i as u32 {
            return Err(LowerError::ParameterId { index: i });
        }
        if !matches!(param.kind, CoreParamKind::Ptr { buf_id } if buf_id == i as u32) {
            return Err(LowerError::PointerBinding { index: i });
        }
        let buffer = &s.domain.buffers[i];
        if !matches!(buffer.dtype, Storage::F32) {
            return Err(LowerError::UnsupportedStorage { index: i });
        }
        if buffer.shape.len() != 1 {
            return Err(LowerError::UnsupportedRank { index: i });
        }
        if !valid_name(&param.name) {
            return Err(LowerError::InvalidParameterName { index: i });
        }
        if same_bytes(&param.name, &l.entry_name) {
            return Err(LowerError::EntryNameAlias { index: i });
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i < l.params.len(),
                forall|k: int| 0 <= k < j ==> (#[trigger] l.params@[k]).name@ != param.name@,
            decreases i - j,
        {
            if same_bytes(&l.params[j].name, &param.name) {
                return Err(LowerError::ParameterNameAlias { first: j, second: i });
            }
            j += 1;
        }
        i += 1;
    }
    Ok(())
}

fn supported(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == spec_supported_inst(*inst),
{
    matches!(inst, KernelInst::LoadParamU32 { .. }
        | KernelInst::LoadParamU64 { .. }
        | KernelInst::ReadSpecial { .. }
        | KernelInst::MovU32 { .. }
        | KernelInst::MovF32 { .. }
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
        | KernelInst::SelpF32 { .. }
        | KernelInst::CvtU64U32 { .. }
        | KernelInst::AddU64 { .. }
        | KernelInst::AddU64Imm { .. }
        | KernelInst::MulWideU32 { .. }
        | KernelInst::SetpU32 { .. }
        | KernelInst::LdGlobalF32 { .. }
        | KernelInst::StGlobalF32 { .. }
        | KernelInst::AddRnF32 { .. }
        | KernelInst::SubRnF32 { .. }
        | KernelInst::MulRnF32 { .. }
        | KernelInst::FmaRnF32 { .. }
        | KernelInst::MaxF32 { .. })
}

spec fn allowed(inst: KernelInst, l: &CoreLaunch) -> bool {
    spec_supported_inst(inst) && match inst {
        KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
        KernelInst::LoadParamU32 { .. } => false,
        _ => true,
    }
}

spec fn straight(stmt: KernelStmt, l: &CoreLaunch) -> bool {
    match stmt {
        KernelStmt::Inst { inst, .. } => allowed(inst, l),
        _ => false,
    }
}

fn check_body(p: &KernelProgram, l: &CoreLaunch) -> (res: Result<(), LowerError>)
    ensures
        res is Ok ==> forall|i: int| 0 <= i < p.body@.len() ==> straight(#[trigger] p.body@[i], l),
{
    let mut i = 0;
    while i < p.body.len()
        invariant
            i <= p.body.len(),
            forall|j: int| 0 <= j < i ==> straight(#[trigger] p.body@[j], l),
        decreases p.body.len() - i,
    {
        match &p.body[i] {
            KernelStmt::Inst { site_id, inst } => {
                if !supported(inst) {
                    return Err(LowerError::UnsupportedOpcode { site_id: *site_id });
                }
                match inst {
                    KernelInst::LoadParamU32 { param_id, .. } => return Err(
                        LowerError::InvalidParameterLoad { site_id: *site_id, param_id: *param_id },
                    ),
                    KernelInst::LoadParamU64 { param_id, .. } if *param_id as usize
                        >= l.params.len() => return Err(
                        LowerError::InvalidParameterLoad { site_id: *site_id, param_id: *param_id },
                    ),
                    _ => {},
                }
            },
            KernelStmt::If { site_id, .. } | KernelStmt::WhileLtU32 { site_id, .. } => return Err(
                LowerError::UnsupportedControlFlow { site_id: *site_id },
            ),
        }
        i += 1;
    }
    Ok(())
}

proof fn lemma_straight(body: Seq<KernelStmt>, p: &KernelProgram, l: &CoreLaunch)
    requires
        forall|i: int| 0 <= i < body.len() ==> straight(#[trigger] body[i], l),
    ensures
        loop_registers_valid(body, p),
        forall|i: int|
            0 <= i < spec_lower_body(body, 1).len() ==> match #[trigger] spec_lower_body(
                body,
                1,
            )[i] {
                FlatPtxLine::Inst { inst } => allowed(inst, l),
                _ => false,
            },
    decreases body,
{
    if body.len() > 0 {
        let rest = body.skip(1);
        assert forall|i: int| 0 <= i < rest.len() implies straight(#[trigger] rest[i], l) by {
            assert(rest[i] == body[i + 1]);
        }
        lemma_straight(rest, p, l);
        assert(straight(body[0], l));
        let head = body[0]->Inst_inst;
        assert(!(head is MbarrierWaitParity));
        let lines = spec_lower_body(body, 1);
        assert(lines == seq![FlatPtxLine::Inst { inst: head }] + spec_lower_body(rest, 1));
        assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => allowed(inst, l),
            _ => false,
        } by {
            if i > 0 {
                assert(lines[i] == spec_lower_body(rest, 1)[i - 1]);
            }
        }
    }
}

// Refinement compares normalized variable-length operands. No such instruction
// belongs to scalar semantics, so we can recover actual line equality here.
proof fn lemma_exact(p: &KernelProgram, l: &CoreLaunch, ast: VerifiedPtxModule)
    requires
        forall|i: int| 0 <= i < p.body@.len() ==> straight(#[trigger] p.body@[i], l),
        spec_ast_refines_program(*l, *p, ast),
    ensures
        loop_registers_valid(p.body@, p),
        ast.lines@ == kernel_lines(p),
        forall|i: int|
            0 <= i < kernel_lines(p).len() ==> match #[trigger] kernel_lines(p)[i] {
                FlatPtxLine::Inst { inst } => allowed(inst, l),
                _ => true,
            },
{
    lemma_straight(p.body@, p, l);
    let body = spec_lower_body(p.body@, 1);
    let lines = kernel_lines(p);
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Inst { inst } => allowed(inst, l),
        _ => true,
    } by {
        if i < body.len() {
            assert(lines[i] == body[i]);
        } else {
            assert(lines[i] == FlatPtxLine::Ret);
        }
    }
    assert(spec_line_values(ast.lines@) == spec_line_values(lines));
    assert forall|i: int| 0 <= i < lines.len() implies ast.lines@[i] == #[trigger] lines[i] by {
        assert(spec_line_values(ast.lines@)[i] == spec_line_values(lines)[i]);
        assert(spec_line_value(ast.lines@[i]) == spec_line_value(lines[i]));
    }
    assert(ast.lines@ =~= lines);
}

/// Check static scalar legality once, retaining exactly the lines encoded.
/// No safety or functional judgment follows from this structural check.
fn lower(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> (res: Result<
    (VerifiedPtxModule, Vec<u8>),
    LowerError,
>)
    requires
        grid_geometry(l),
    ensures
        res is Ok ==> {
            let (ast, bytes) = res->Ok_0;
            &&& f32_abi_valid(s, l)
            &&& grid_register_budget(p, l)
            &&& kernel_program_valid(p, l)
            &&& spec_ast_refines_program(*l, *p, ast)
            &&& ast.lines@ == kernel_lines(p)
            &&& bytes@ == spec_encode_ptx_module(*l, ast)
            &&& spec_ptx_refines_program(*l, *p, bytes@)
        },
{
    check_launch(s, l, p)?;
    check_body(p, l)?;
    if let Err(e) = validate_program_regs_and_arch(p, l) {
        return Err(LowerError::Operand(e));
    }
    let (ast, bytes) = match lower_and_encode_ptx(l, p) {
        Ok(pair) => pair,
        Err(e) => return Err(LowerError::Emit(e)),
    };
    proof {
        lemma_ast_refines_labels_unique_and_scoped(*l, *p, ast);
        lemma_exact(p, l, ast);
    }
    Ok((ast, bytes))
}

/// Work limits for this scalar algorithm only, not restrictions on the
/// canonical formats or the independent execution relation.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Limit {
    SpecBytes,
    ProgramBytes,
    LaunchBytes,
    Projection,
    Parameter { index: usize },
}

const WORK_LIMIT: usize = 16_777_216;

// Bound output visits and frame-to-text growth *before* repeated name
// comparisons, PTX encoding, register allocation or replay. All accepted
// bodies are flat; one source statement emits one line, plus the final Ret.
fn capacity(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, threads: u64) -> (out: Result<
    usize,
    Limit,
>) {
    let Some(lines) = p.body.len().checked_add(1) else {
        return Err(Limit::Projection);
    };
    // The merged store ledger may be scanned for each new store. Count
    // all thread visits in both factors, including threads without stores.
    if threads > WORK_LIMIT as u64 {
        return Err(Limit::Projection);
    }
    let Some(steps) = lines.checked_mul(threads as usize) else {
        return Err(Limit::Projection);
    };
    let Some(visits) = steps.checked_add(s.domain.buffers.len()) else {
        return Err(Limit::Projection);
    };
    let Some(width) = steps.checked_add(s.math.nodes.len()) else {
        return Err(Limit::Projection);
    };
    let Some(work) = visits.checked_mul(width) else {
        return Err(Limit::Projection);
    };
    if work > WORK_LIMIT {
        return Err(Limit::Projection);
    }
    let mut i = 0;
    let mut comparisons_left = WORK_LIMIT;
    while i < l.params.len()
        invariant
            i <= l.params.len(),
        decreases l.params.len() - i,
    {
        let Some(chars) = visits.checked_mul(l.params[i].name.len()) else {
            return Err(Limit::Parameter { index: i });
        };
        if chars > WORK_LIMIT {
            return Err(Limit::Parameter { index: i });
        }
        // Check the entry and every preceding symbol. Each same_bytes
        // compares lengths first, then at most this many bytes.

        let Some(width) = l.params[i].name.len().checked_add(1) else {
            return Err(Limit::Parameter { index: i });
        };
        let Some(cost) = (i + 1).checked_mul(width) else {
            return Err(Limit::Parameter { index: i });
        };
        if cost > comparisons_left {
            return Err(Limit::Parameter { index: i });
        }
        comparisons_left -= cost;
        i += 1;
    }
    Ok(visits)
}

/// The source of a preparation failure. Resource limits and missing support
/// are not evidence of a malformed input or a behavior that violates the spec.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PrepareError {
    WorkLimit(Limit),
    Spec(WireError),
    Program(WireError),
    Launch(WireError),
    Graph(GraphError),
    InvalidPolicies,
    UnsupportedDomain,
    Lower(LowerError),
}

/// Decoded inputs and their derived views. This is ordinary data, not a verdict.
pub struct Prepared {
    /// Total declared threads, charged before lowering and replay.
    pub threads: u64,
    /// Maximum cells for a separate all-output definedness check.
    pub max_cells: usize,
    pub contract: OpSpec,
    pub program: KernelProgram,
    pub launch: CoreLaunch,
    pub outputs: Vec<Option<usize>>,
    pub module: VerifiedPtxModule,
    pub ptx: Vec<u8>,
}

impl Prepared {
    pub open spec fn bound(&self, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>) -> bool {
        &&& canonical_spec(self.contract, s)
        &&& canonical_program(self.program, p)
        &&& canonical_launch(self.launch, l)
        &&& indexed(&self.contract, self.outputs@)
        &&& numerics_well_formed(&self.contract)
        &&& static_f32(&self.contract)
        &&& f32_abi_valid(&self.contract, &self.launch)
        &&& grid_geometry(&self.launch)
        &&& self.threads == grid_threads(&self.launch)
        &&& grid_register_budget(&self.program, &self.launch)
        &&& kernel_program_valid(&self.program, &self.launch)
        &&& spec_ast_refines_program(self.launch, self.program, self.module)
        &&& self.module.lines@ == kernel_lines(&self.program)
        &&& self.ptx@ == spec_encode_ptx_module(self.launch, self.module)
        &&& spec_ptx_refines_program(self.launch, self.program, self.ptx@)
    }
}

/// Read each exact frame, including any trailing bytes, before inspecting the
/// operator or launch. No Rust author code, PTX text or hint is an input here.
pub fn prepare(s: &[u8], p: &[u8], l: &[u8]) -> (res: Result<Prepared, PrepareError>)
    ensures
        res is Ok ==> res->Ok_0.bound(s@, p@, l@),
{
    if s.len() > WORK_LIMIT {
        return Err(PrepareError::WorkLimit(Limit::SpecBytes));
    }
    if p.len() > WORK_LIMIT {
        return Err(PrepareError::WorkLimit(Limit::ProgramBytes));
    }
    if l.len() > WORK_LIMIT {
        return Err(PrepareError::WorkLimit(Limit::LaunchBytes));
    }
    let contract = match read_spec(s) {
        Ok(v) => v,
        Err(e) => return Err(PrepareError::Spec(e)),
    };
    let program = match read_program(p) {
        Ok(v) => v,
        Err(e) => return Err(PrepareError::Program(e)),
    };
    let launch = match read_launch(l) {
        Ok(v) => v,
        Err(e) => return Err(PrepareError::Launch(e)),
    };
    let outputs = match index_outputs(&contract) {
        Ok(v) => v,
        Err(e) => return Err(PrepareError::Graph(e)),
    };
    if !valid_policies(&contract) {
        return Err(PrepareError::InvalidPolicies);
    }
    if !supports_static_f32(&contract) {
        return Err(PrepareError::UnsupportedDomain);
    }
    let threads = match threads(&launch) {
        Ok(n) => n,
        Err(e) => return Err(PrepareError::Lower(e)),
    };
    let max_cells = match capacity(&contract, &program, &launch, threads) {
        Ok(n) => n,
        Err(limit) => return Err(PrepareError::WorkLimit(limit)),
    };
    let (module, ptx) = match lower(&contract, &program, &launch) {
        Ok(pair) => pair,
        Err(e) => return Err(PrepareError::Lower(e)),
    };
    Ok(Prepared { threads, max_cells, contract, program, launch, outputs, module, ptx })
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::operands::OperandIssue;
    use verikernel_model::ir::KernelInst::*;
    use verikernel_model::launch::{CoreParamDecl, TargetArch};
    use verimath_check::numerics::affine::Cell;
    use verimath_model::opspec::{
        Access, BufferDecl, Domain, Effects, Expr, Extent, Math, Mode, Numerics, OutputDef,
        TolerancePolicy, ValueId,
    };
    use verimath_model::opspec::{BinaryOp, ToleranceScale};
    use verimath_model::CoreDy;

    const RD: Reg64 = Reg64 { id: 1 };
    const TMP: Reg64 = Reg64 { id: 0 };
    const F: RegF32 = RegF32 { id: 2 };
    const R: Reg32 = Reg32 { id: 0 };

    fn buffer() -> BufferDecl {
        BufferDecl {
            dtype: Storage::F32,
            shape: vec![Extent::Const { val: 1 }],
            value_range: None,
            elem_invariant: None,
        }
    }

    pub(super) fn inputs(arch: TargetArch) -> (OpSpec, CoreLaunch) {
        let s = OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                buffers: vec![buffer(), buffer()],
                constraints: vec![],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 0,
                        index: ValueId { node: 0, output: 0 },
                    },
                ],
                outputs: vec![OutputDef {
                    target: 1,
                    body: ValueId { node: 1, output: 0 },
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::ExactBits),
                output_tolerance: vec![None, None],
            },
            effects: Effects {
                access: vec![Access::In, Access::Out],
                null_slot_protected: vec![false, false],
            },
        };
        let param = |i, name: &[u8]| CoreParamDecl {
            param_id: i,
            name: name.to_vec(),
            kind: CoreParamKind::Ptr { buf_id: i },
        };
        let l = CoreLaunch {
            entry_name: b"_scatter42".to_vec(),
            target_arch: arch,
            block: [1; 3],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: hw_profile(arch).caps.max_smem_bytes,
            maxnreg: None,
            params: vec![param(0, b"a_9"), param(1, b"a_90")],
            tensor_maps: vec![],
            shared_regions: vec![],
        };
        (s, l)
    }

    pub(super) fn program(insts: Vec<KernelInst>) -> KernelProgram {
        KernelProgram {
            reg_p_count: 0,
            reg_h_count: 0,
            reg_r_count: 1,
            reg_rd_count: 2,
            reg_f_count: 3,
            body: insts
                .into_iter()
                .enumerate()
                .map(|(i, inst)| KernelStmt::Inst {
                    site_id: 100 + i as u32,
                    inst,
                })
                .collect(),
        }
    }

    #[test]
    fn exact_frames_do_not_substitute_for_each_other_or_for_the_contract() {
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        let mut p = program(vec![LoadParamU64 {
            dst_rd: RD,
            param_id: 1,
        }]);
        let (sb, pb, lb) = (
            freeze_spec(&s).unwrap(),
            freeze_program(&p).unwrap(),
            freeze_launch(&l).unwrap(),
        );
        assert_eq!(
            prepare(&lb, &pb, &sb).err(),
            Some(PrepareError::Spec(WireError::InvalidTag))
        );
        assert_eq!(
            prepare(&sb, &pb[..pb.len() - 1], &lb).err(),
            Some(PrepareError::Program(WireError::Truncated))
        );
        let mut trailing = lb.clone();
        trailing.push(0);
        assert_eq!(
            prepare(&sb, &pb, &trailing).err(),
            Some(PrepareError::Launch(WireError::TrailingBytes))
        );

        let first = prepare(&sb, &pb, &lb).unwrap();
        p.body[0] = KernelStmt::Inst {
            site_id: 12,
            inst: LoadParamU64 {
                dst_rd: RD,
                param_id: 1,
            },
        };
        let revised = freeze_program(&p).unwrap();
        let second = prepare(&sb, &revised, &lb).unwrap();
        assert_ne!(pb, revised);
        assert_eq!(first.ptx, second.ptx);
        assert_ne!(first.program, second.program);

        l.params.swap(0, 1);
        assert_eq!(
            prepare(&sb, &pb, &freeze_launch(&l).unwrap()).err(),
            Some(PrepareError::Lower(LowerError::ParameterId { index: 0 }))
        );
        s.numerics.default_tolerance = None;
        assert_eq!(
            prepare(&freeze_spec(&s).unwrap(), &pb, &lb).err(),
            Some(PrepareError::InvalidPolicies)
        );
        s.math.outputs[0].body.output = 1;
        assert_eq!(
            prepare(&freeze_spec(&s).unwrap(), &pb, &lb).err(),
            Some(PrepareError::Graph(GraphError::OutputValue { index: 0 }))
        );
    }

    #[test]
    fn direct_and_indexed_with_reuse_and_fma() {
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let (s, l) = inputs(arch);
            let a = RegF32 { id: 0 };
            let b = RegF32 { id: 1 };
            for indexed in [false, true] {
                let mut body = vec![LoadParamU64 {
                    dst_rd: RD,
                    param_id: 0,
                }];
                if indexed {
                    body.extend([
                        ReadSpecial {
                            dst_r: R,
                            reg: SpecialReg::TidX,
                        },
                        MulWideU32 {
                            dst_rd: TMP,
                            lhs_r: R,
                            rhs_u32: U32Operand::Imm { val: 4 },
                        },
                        AddU64 {
                            dst_rd: RD,
                            lhs_rd: RD,
                            rhs_rd: TMP,
                        },
                    ]);
                }
                body.extend([
                    LdGlobalF32 {
                        dst_f: F,
                        addr_rd: RD,
                    },
                    LoadParamU64 {
                        dst_rd: RD,
                        param_id: 1,
                    },
                ]);
                if indexed {
                    body.extend([
                        AddU64 {
                            dst_rd: RD,
                            lhs_rd: RD,
                            rhs_rd: TMP,
                        },
                        MovF32 {
                            dst_f: a,
                            src_f32: F32Operand::Bits { bits: 0x3f80_0000 },
                        },
                        MovF32 {
                            dst_f: b,
                            src_f32: F32Operand::Bits { bits: 0 },
                        },
                        FmaRnF32 {
                            dst_f: F,
                            a_f: F,
                            b_f: a,
                            c_f: b,
                        },
                    ]);
                }
                body.push(StGlobalF32 {
                    addr_rd: RD,
                    val_f: F,
                });
                let p = program(body);
                let frozen = prepare(
                    &freeze_spec(&s).unwrap(),
                    &freeze_program(&p).unwrap(),
                    &freeze_launch(&l).unwrap(),
                )
                .unwrap();
                let run = replay::replay(
                    &mut guidance::Guide::empty(),
                    &frozen,
                    replay::unit_coords(),
                )
                .unwrap();
                let cell = |buffer| verimath_check::numerics::affine::Cell { buffer, index: 0 };
                assert_eq!(run.steps, p.body.len());
                assert_eq!(run.writes, [cell(1)]);
                assert_eq!(run.values[0].ideal.variable, Some(cell(0)));
                assert_eq!(coverage::complete(&s, &run.writes), Ok(()));
                assert_eq!(frozen.outputs, [None, Some(0)]);
                assert_eq!(frozen.ptx, verikernel_format::encode_ptx(&l, &p).unwrap());
                let ast = frozen.module;
                assert_eq!(ast.target_arch, arch);
                assert_eq!(ast.entry_name, l.entry_name);
                let expected = p
                    .body
                    .into_iter()
                    .map(|stmt| match stmt {
                        KernelStmt::Inst { inst, .. } => FlatPtxLine::Inst { inst },
                        _ => panic!("expected a straight-line instruction"),
                    })
                    .chain([FlatPtxLine::Ret])
                    .collect::<Vec<_>>();
                assert_eq!(ast.lines, expected);
            }
        }
    }

    #[test]
    fn replay_stops_at_the_first_unresolved_transfer_not_at_ret() {
        let (s, l) = inputs(TargetArch::Sm90a);
        let a = freeze_spec(&s).unwrap();
        let b = freeze_launch(&l).unwrap();
        let run = |insts| {
            let p = freeze_program(&program(insts)).unwrap();
            replay::replay(
                &mut guidance::Guide::empty(),
                &prepare(&a, &p, &b).unwrap(),
                replay::unit_coords(),
            )
        };
        let state = run(vec![]).unwrap();
        assert_eq!(state.steps, 0);
        assert_eq!(
            coverage::complete(&s, &state.writes),
            Err(coverage::Gap::Missing(Cell {
                buffer: 1,
                index: 0
            }))
        );
        let first = LoadParamU64 {
            dst_rd: RD,
            param_id: 0,
        };
        let offset = AddU64Imm {
            dst_rd: RD,
            lhs_rd: RD,
            imm64: 4,
        };
        let bad = LdGlobalF32 {
            dst_f: F,
            addr_rd: RD,
        };
        assert!(matches!(
            run(vec![first, offset, bad]),
            Err(replay::Stop::Address { pc: 1 })
        ));
        assert!(matches!(
            run(vec![StGlobalF32 {
                addr_rd: RD,
                val_f: F
            }]),
            Err(replay::Stop::Memory { pc: 0 })
        ));
        let undef = FmaRnF32 {
            dst_f: F,
            a_f: F,
            b_f: F,
            c_f: F,
        };
        assert!(matches!(
            run(vec![undef]),
            Err(replay::Stop::Float { pc: 0 })
        ));
    }

    fn bounded(e: i64) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 1, e },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        }
    }

    fn affine_pair(arch: TargetArch, addend: u32) -> (OpSpec, KernelProgram, CoreLaunch) {
        let (mut s, mut l) = inputs(arch);
        s.domain.buffers.push(buffer());
        s.effects.access.push(Access::Out);
        s.effects.null_slot_protected.push(false);
        s.numerics.mode = Mode::ExactAlgebraic;
        s.numerics.default_tolerance = Some(bounded(-24));
        s.numerics.output_tolerance.push(None);
        s.math.nodes.extend([
            Expr::RealLit {
                real_val: CoreDy { m: 1, e: -24 },
            },
            Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: ValueId { node: 1, output: 0 },
                rhs: ValueId { node: 2, output: 0 },
            },
        ]);
        s.math.outputs.insert(
            0,
            OutputDef {
                target: 2,
                body: ValueId { node: 3, output: 0 },
            },
        );
        l.params.push(CoreParamDecl {
            param_id: 2,
            name: b"independent".to_vec(),
            kind: CoreParamKind::Ptr { buf_id: 2 },
        });
        let a = RegF32 { id: 0 };
        let b = RegF32 { id: 1 };
        let p = program(vec![
            LoadParamU64 {
                dst_rd: RD,
                param_id: 0,
            },
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::TidX,
            },
            MulWideU32 {
                dst_rd: TMP,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            AddU64 {
                dst_rd: RD,
                lhs_rd: RD,
                rhs_rd: TMP,
            },
            LdGlobalF32 {
                dst_f: F,
                addr_rd: RD,
            },
            LoadParamU64 {
                dst_rd: RD,
                param_id: 1,
            },
            StGlobalF32 {
                addr_rd: RD,
                val_f: F,
            },
            MovF32 {
                dst_f: a,
                src_f32: F32Operand::Bits { bits: 0x3f80_0000 },
            },
            MovF32 {
                dst_f: b,
                src_f32: F32Operand::Bits { bits: addend },
            },
            FmaRnF32 {
                dst_f: F,
                a_f: F,
                b_f: a,
                c_f: b,
            },
            LoadParamU64 {
                dst_rd: RD,
                param_id: 2,
            },
            AddU64 {
                dst_rd: RD,
                lhs_rd: RD,
                rhs_rd: TMP,
            },
            StGlobalF32 {
                addr_rd: RD,
                val_f: F,
            },
        ]);
        (s, p, l)
    }

    #[test]
    fn certify_all_outputs_and_refute_ideal_and_spacing_errors_separately() {
        use truth::Violation;
        use verdict::{verify, Verdict};
        let expected = Cell {
            buffer: 2,
            index: 0,
        };
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let (mut s, p, l) = affine_pair(arch, 0x3380_0000);
            let sb = freeze_spec(&s).unwrap();
            let pb = freeze_program(&p).unwrap();
            let lb = freeze_launch(&l).unwrap();
            let Verdict::Pass(k) = verify(&sb, &pb, &lb, None).verdict else {
                panic!("valid affine pair")
            };
            assert_eq!(k.emit(), verikernel_format::encode_ptx(&l, &p).unwrap());
            assert_eq!(k.frames(), (sb.as_slice(), pb.as_slice(), lb.as_slice()));
            // Dropping half an ulp would fit this budget at zero. Exact algebra still fails.
            let (_, wrong, _) = affine_pair(arch, 0);
            let wb = freeze_program(&wrong).unwrap();
            assert!(matches!(verify(&sb, &wb, &lb, None).verdict,
                Verdict::Fail(Violation::IdealAtZero { output: 0, cell, steps: 13 }) if cell == expected));
            // One plus half an ulp is not within a quarter ulp of any F32.
            s.numerics.output_tolerance[2] = Some(bounded(-25));
            let tight = freeze_spec(&s).unwrap();
            assert!(matches!(verify(&tight, &pb, &lb, None).verdict,
                Verdict::Fail(Violation::NoWordAtOne { output: 0, cell }) if cell == expected));
        }
    }

    #[test]
    fn malformed_unsupported_and_unproved_results_are_not_refutations() {
        use verdict::{verify, Pending, Verdict};
        let (mut s, mut p, mut l) = affine_pair(TargetArch::Sm120a, 0x3380_0000);
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&p).unwrap();
        let lb = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb[..2], None).verdict,
            Verdict::Invalid(PrepareError::Launch(_))
        ));
        l.block[0] = 2;
        let wide = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &wide, None).verdict,
            Verdict::Inconclusive(Pending::Thread {
                thread: 1,
                stop: replay::Stop::Address { pc: 3 }
            })
        ));
        p.body.pop();
        let missing = freeze_program(&p).unwrap();
        assert!(matches!(
            verify(&sb, &missing, &lb, None).verdict,
            Verdict::Fail(truth::Violation::MissingStore {
                cell: Cell {
                    buffer: 2,
                    index: 0
                },
                steps: 12
            })
        ));
        // A wrong variable with the same zero intercept is not a witness at zero.
        s.math.outputs[1].body = ValueId { node: 2, output: 0 };
        s.math.nodes[2] = Expr::RealLit {
            real_val: CoreDy { m: 0, e: 0 },
        };
        let unknown = freeze_spec(&s).unwrap();
        assert!(matches!(
            verify(&unknown, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Output(outputs::Issue::Mismatch {
                cell: Cell {
                    buffer: 1,
                    index: 0
                },
                ..
            }))
        ));
    }

    #[test]
    fn common_prefixes_exhaust_the_joint_name_budget_before_lowering() {
        use crate::{verify, Pending, Verdict};
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        for _ in 2..256 {
            s.domain.buffers.push(buffer());
            s.numerics.output_tolerance.push(None);
            s.effects.access.push(Access::In);
            s.effects.null_slot_protected.push(false);
        }
        l.params = (0..256)
            .map(|i| CoreParamDecl {
                param_id: i,
                name: format!("p{i:0511}").into_bytes(),
                kind: CoreParamKind::Ptr { buf_id: i },
            })
            .collect();
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(vec![LoadParamU64 {
            dst_rd: RD,
            param_id: 1,
        }]))
        .unwrap();
        // 513 * (1 + ... + 255) fits. Adding the last distinct name does not.
        assert!(matches!(
            verify(&sb, &pb, &freeze_launch(&l).unwrap(), None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::WorkLimit(
                Limit::Parameter { index: 255 }
            )))
        ));
    }

    #[test]
    fn classify_truncation_limits_unsupported_transfers_and_bitwise_rounding() {
        use crate::{verify, Pending, Verdict};
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let load = MovF32 {
            dst_f: F,
            src_f32: F32Operand::Bits { bits: 0x3f80_0000 },
        };
        let add = AddRnF32 {
            dst_f: F,
            lhs_f: F,
            rhs_f32: F32Operand::Bits { bits: 0 },
        };
        let pb = freeze_program(&program(vec![load, add])).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &[b'L', 1, 255, 255, 255, 255], None).verdict,
            Verdict::Invalid(PrepareError::Launch(WireError::Truncated))
        ));
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Execution(replay::Stop::Unsupported { pc: 1 }))
        ));
        let big = program(
            (0..4096)
                .map(|_| MovU32 {
                    dst_r: R,
                    src_u32: U32Operand::Imm { val: 1 },
                })
                .collect(),
        );
        let many = freeze_program(&big).unwrap();
        assert!(matches!(
            verify(&sb, &many, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::WorkLimit(
                Limit::Projection
            )))
        ));
        // Bound repeated PTX symbol growth, not just each frame independently.
        let pb = freeze_program(&program(
            (0..1024)
                .map(|_| LoadParamU64 {
                    dst_rd: RD,
                    param_id: 0,
                })
                .collect(),
        ))
        .unwrap();
        l.params[0].name = vec![b'a'; 16384];
        assert!(matches!(
            verify(&sb, &pb, &freeze_launch(&l).unwrap(), None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::WorkLimit(
                Limit::Parameter { index: 0 }
            )))
        ));
        s.math.nodes[1] = Expr::RealLit {
            real_val: CoreDy {
                m: (1 << 24) + 1,
                e: -24,
            },
        };
        let rounded = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(vec![
            LoadParamU64 {
                dst_rd: RD,
                param_id: 1,
            },
            MovF32 {
                dst_f: F,
                src_f32: F32Operand::Bits { bits: 0x3f80_0000 },
            },
            StGlobalF32 {
                addr_rd: RD,
                val_f: F,
            },
        ]))
        .unwrap();
        let report = verify(&rounded, &pb, &lb, None);
        assert!(matches!(
            report.verdict,
            Verdict::Inconclusive(Pending::Output(outputs::Issue::Mismatch {
                mismatch: compare::Mismatch::ExactBitsUnsupported,
                ..
            }))
        ));
        assert_eq!(report.work.dense_nodes, 0);
    }

    #[test]
    fn advice_never_weakens_the_store_or_the_floating_point_budget() {
        use crate::advice::{Issue, Reason};
        use crate::{verify, Verdict, Violation};
        use verikernel_format::hint::{Hints, Represents};
        let (mut s, mut p, l) = affine_pair(TargetArch::Sm120a, 0x3380_0000);
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&p).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let early = Represents {
            statement: 4,
            result: F,
            value: s.math.outputs[1].body,
            index: 0,
        };
        let late = Represents {
            statement: 9,
            result: F,
            value: s.math.outputs[0].body,
            index: 0,
        };
        let base = verify(&sb, &pb, &lb, None);
        let Verdict::Pass(plain) = base.verdict else {
            panic!("baseline")
        };
        let attempt = |rows: &[Represents]| {
            let hints = Hints {
                contract: &sb,
                program: &pb,
                launch: &lb,
                observations: rows,
            };
            let r = verify(&sb, &pb, &lb, Some(&hints));
            let Verdict::Pass(k) = r.verdict else {
                panic!("hint cannot remove a proof")
            };
            assert_eq!(k.emit(), plain.emit());
            assert_eq!(k.frames(), plain.frames());
            r.work
        };
        let both = attempt(&[late, early]);
        assert_eq!((both.dense_nodes, both.reused), (0, 2));
        assert_eq!(both.unresolved, None);
        let wrong = Represents {
            value: late.value,
            ..early
        };
        let work = attempt(&[wrong]);
        assert_eq!(work.unresolved, Some(wrong));
        assert_eq!(work.dense_nodes, base.work.dense_nodes);
        let off = Represents { index: 1, ..early };
        assert_eq!(attempt(&[off]).unresolved, Some(off));
        let duplicate = attempt(&[early, early, late]);
        assert_eq!(duplicate.reused, 2);
        assert_eq!(
            duplicate.issue,
            Some(Issue::Row {
                index: 1,
                reason: Reason::Duplicate
            })
        );
        let conflict = attempt(&[wrong, early, late]);
        assert_eq!(
            conflict.issue,
            Some(Issue::Row {
                index: 1,
                reason: Reason::Conflict
            })
        );
        assert_eq!(conflict.reused, 1);
        assert_eq!(attempt(&[late; 65]).issue, Some(Issue::Oversized));
        // A change in source location affects the program even though it does not affect PTX.
        let KernelStmt::Inst { site_id, .. } = &mut p.body[0] else {
            panic!("expected an instruction at the changed source location")
        };
        *site_id += 1000;
        let moved = freeze_program(&p).unwrap();
        let hints = Hints {
            contract: &sb,
            program: &pb,
            launch: &lb,
            observations: &[late],
        };
        let stale = verify(&sb, &moved, &lb, Some(&hints));
        assert_eq!(stale.work.issue, Some(Issue::Foreign));
        let Verdict::Pass(k) = stale.verdict else {
            panic!("independent fallback")
        };
        assert_eq!(k.emit(), plain.emit());
        // The locally proved equation is true, but this store consumes another definition.
        let KernelStmt::Inst {
            inst: StGlobalF32 { val_f, .. },
            ..
        } = &mut p.body[12]
        else {
            panic!("expected the final output store")
        };
        *val_f = RegF32 { id: 0 };
        let wrong_store = freeze_program(&p).unwrap();
        let local = Hints {
            program: &wrong_store,
            ..hints
        };
        let failed = verify(&sb, &wrong_store, &lb, Some(&local));
        assert_eq!(failed.work.discarded, Some(late));
        let (Verdict::Fail(a), Verdict::Fail(b)) =
            (failed.verdict, verify(&sb, &wrong_store, &lb, None).verdict)
        else {
            panic!("wrong final operand")
        };
        assert_eq!(a, b);
        assert!(matches!(a, Violation::IdealAtZero { output: 0, .. }));
        s.numerics.output_tolerance[2] = Some(bounded(-25));
        let tight = freeze_spec(&s).unwrap();
        let strict = Hints {
            contract: &tight,
            program: &pb,
            launch: &lb,
            observations: &[late],
        };
        assert!(matches!(
            verify(&tight, &pb, &lb, Some(&strict)).verdict,
            Verdict::Fail(Violation::NoWordAtOne { output: 0, .. })
        ));
    }

    #[test]
    fn an_unproved_domain_is_not_a_missing_write_witness() {
        use crate::{verify, Pending, Verdict};
        let (mut s, l) = inputs(TargetArch::Sm90);
        s.domain.buffers[1].shape = vec![Extent::Const { val: 1 << 32 }];
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(vec![])).unwrap();
        let lb = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Coverage(coverage::Gap::Missing(Cell {
                buffer: 1,
                index: 0
            })))
        ));
    }

    #[test]
    fn name_namespace_and_abi_are_checked_by_position() {
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        let p = program(vec![]);
        l.params[1].name = l.params[0].name.clone();
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::ParameterNameAlias {
                first: 0,
                second: 1
            })
        );
        l.params[1].name = l.entry_name.clone();
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::EntryNameAlias { index: 1 })
        );
        for name in ["", "_", "L_", "L_1", "L_DONE", "L_user", "9x", "x$", "x-"] {
            l.params[1].name = name.as_bytes().to_vec();
            assert_eq!(
                lower(&s, &p, &l),
                Err(LowerError::InvalidParameterName { index: 1 })
            );
        }
        l.params[1].name = b"L1".to_vec();
        l.params[1].kind = CoreParamKind::Ptr { buf_id: 0 };
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::PointerBinding { index: 1 })
        );
        l.params[1].kind = CoreParamKind::Ptr { buf_id: 1 };
        s.domain.buffers[1].shape.push(Extent::Const { val: 1 });
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::UnsupportedRank { index: 1 })
        );
    }

    #[test]
    fn whole_grid_limits_precede_replay() {
        use crate::{verify, Pending, Verdict};
        let (s, mut l) = inputs(TargetArch::Sm120a);
        let mut p = program(vec![]);
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&p).unwrap();
        l.grid[0] = DimExpr::Const { val: 4_294_967_297 };
        assert!(matches!(
            verify(&sb, &pb, &freeze_launch(&l).unwrap(), None).verdict,
            Verdict::Invalid(PrepareError::Lower(LowerError::InvalidGrid { axis: 0 }))
        ));
        l.grid[0] = DimExpr::Const { val: 2_147_483_647 };
        l.block[0] = 1024;
        assert!(matches!(
            verify(&sb, &pb, &freeze_launch(&l).unwrap(), None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::WorkLimit(
                Limit::Projection
            )))
        ));
        l.grid[0] = DimExpr::Const { val: 1 };
        l.block[2] = 2;
        assert!(matches!(
            verify(&sb, &pb, &freeze_launch(&l).unwrap(), None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::Lower(
                LowerError::UnsupportedBlock { axis: 2 }
            )))
        ));
        l.block[2] = 1;
        p.reg_rd_count = 30;
        let valid = prepare(
            &sb,
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        assert_eq!(valid.threads, 1024);
        p.reg_h_count = 1;
        assert_eq!(
            prepare(
                &sb,
                &freeze_program(&p).unwrap(),
                &freeze_launch(&l).unwrap()
            )
            .err(),
            Some(PrepareError::Lower(LowerError::RegisterBudget {
                words: 65 * 1024,
                limit: 65_536
            }))
        );
    }

    #[test]
    fn word_budget_includes_both_halves_of_pointers() {
        let (s, mut l) = inputs(TargetArch::Sm120a);
        let mut p = program(vec![]);
        for n in [16, 25, 256] {
            l.maxnreg = Some(n);
            assert_eq!(lower(&s, &p, &l), Err(LowerError::InvalidMaxNReg));
        }
        l.maxnreg = Some(24);
        p.reg_rd_count = 10;
        assert_eq!(lower(&s, &p, &l).unwrap().0.maxnreg, Some(24));
        p.reg_h_count = 1;
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::RegisterBudget {
                words: 25,
                limit: 24
            })
        );
        l.maxnreg = None;
        p.reg_rd_count = u32::MAX;
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::RegisterBudget {
                words: 2 * u32::MAX as u64 + 5,
                limit: 255
            })
        );
        p.reg_rd_count = 1;
        l.max_smem_limit += 1;
        assert_eq!(lower(&s, &p, &l), Err(LowerError::SharedMemoryLimit));
    }

    #[test]
    fn operand_and_support_errors_keep_the_source_site() {
        let (s, l) = inputs(TargetArch::Sm120a);
        let check = |inst| {
            lower(
                &s,
                &program(vec![
                    LoadParamU64 {
                        dst_rd: RD,
                        param_id: 0,
                    },
                    inst,
                ]),
                &l,
            )
        };
        assert_eq!(
            check(BarSync),
            Err(LowerError::UnsupportedOpcode { site_id: 101 })
        );
        assert_eq!(
            check(LoadParamU32 {
                dst_r: R,
                param_id: 1
            }),
            Err(LowerError::InvalidParameterLoad {
                site_id: 101,
                param_id: 1
            })
        );
        assert_eq!(
            check(LoadParamU64 {
                dst_rd: RD,
                param_id: 2
            }),
            Err(LowerError::InvalidParameterLoad {
                site_id: 101,
                param_id: 2
            })
        );
        assert_eq!(
            check(MovF32 {
                dst_f: F,
                src_f32: F32Operand::Reg {
                    reg: RegF32 { id: 3 }
                }
            }),
            Err(LowerError::Operand(OperandError {
                site_id: 101,
                code: OperandIssue::InvalidRegisterIndex,
            }))
        );
        let mut p = program(vec![]);
        p.body.push(KernelStmt::If {
            site_id: 91,
            cond: Pred { id: 0 },
            then_body: vec![],
            else_body: vec![],
        });
        assert_eq!(
            lower(&s, &p, &l),
            Err(LowerError::UnsupportedControlFlow { site_id: 91 })
        );
    }
}
