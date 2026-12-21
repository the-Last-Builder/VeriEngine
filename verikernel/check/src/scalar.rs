//! Bounded scalar checker. Only `verdict::verify` decides a complete submission.
use crate::access::same_bytes;
use crate::model_proofs::geometry::core::*;
use crate::operands::{validate_program_regs_and_arch, OperandError};
use crate::profile::hw_profile;
use verikernel_format::emit::{byte_in_range, lower_and_encode_ptx, EmitError};
use verikernel_format::encoding_lemmas::*;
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
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

pub mod address;
pub mod assembly;
pub mod body;
pub mod compare;
pub mod completion;
pub mod control;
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
pub mod shared_launch;
pub mod spacing;
pub mod symbolic_domain;
pub mod tensor;
pub mod truth;
pub mod verdict;

verus! {

/// Locations are zero-based declaration indices or source site IDs. Unsupported
/// features are outside this checker, not counterexamples to the specification.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LowerError {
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
    InvalidMaxNReg,
    RegisterBudget { words: u64, limit: u32 },
    BodyCapacity,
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
        static_vectors(s),
        grid_geometry(l),
    ensures
        res is Ok ==> vector_parameters(s, l),
        res is Ok ==> verikernel_model::launch::placement::static_shared(l),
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
    if !l.tensor_maps.is_empty() {
        return Err(LowerError::UnsupportedTensorMaps);
    }
    let caps = hw_profile(l.target_arch).caps;
    if l.max_smem_limit > caps.max_smem_bytes {
        return Err(LowerError::SharedMemoryLimit);
    }
    if !shared_launch::valid(l) {
        return Err(LowerError::UnsupportedSharedMemory);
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
            static_vectors(s),
            i <= l.params.len() == s.domain.buffers.len(),
            8 * l.params.len() <= 32764,
            forall|j: int|
                0 <= j < i ==> {
                    let param = #[trigger] l.params@[j];
                    &&& param.param_id == j && param.kind == (CoreParamKind::Ptr {
                        buf_id: j as u32,
                    })
                    &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
                    &&& verikernel_model::effects::element::supported(s.domain.buffers@[j].dtype)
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
        proof {
            assert(vector_buffer(&s.domain.buffers@[i as int]));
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

/// Check static legality once, retaining exactly the lines encoded.
/// No safety or functional judgment follows from this structural check.
fn lower(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> (res: Result<
    (VerifiedPtxModule, Vec<u8>),
    LowerError,
>)
    requires
        static_vectors(s),
        grid_geometry(l),
        body::admissible(&p.body, l),
    ensures
        res is Ok ==> {
            let (ast, bytes) = res->Ok_0;
            &&& vector_parameters(s, l)
            &&& verikernel_model::launch::placement::static_shared(l)
            &&& grid_register_budget(p, l)
            &&& kernel_program_valid(p, l)
            &&& spec_ast_refines_program(*l, *p, ast)
            &&& ast.lines@ == kernel_lines(p)
            &&& bytes@ == spec_encode_ptx_module(*l, ast)
            &&& spec_ptx_refines_program(*l, *p, bytes@)
        },
{
    check_launch(s, l, p)?;
    if let Err(e) = validate_program_regs_and_arch(p, l) {
        return Err(LowerError::Operand(e));
    }
    let (ast, bytes) = match lower_and_encode_ptx(l, p) {
        Ok(pair) => pair,
        Err(e) => return Err(LowerError::Emit(e)),
    };
    proof {
        lemma_ast_refines_labels_unique_and_scoped(*l, *p, ast);
        body::lemma_allowed(p, l);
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
    Shared { index: usize },
}

const WORK_LIMIT: usize = 16_777_216;

// Full-warp replay charges 32 lane fetches per service unit. Count every
// possible global write individually: W bounds the ledger cross-product by
// W², and F lane fetches scanning at most S local stores each cost at most
// ceil(F/32) * W since W = threads * S and threads >= 32.
fn visits(s: &OpSpec, l: &CoreLaunch, steps: usize, writes: Option<usize>) -> Option<usize> {
    let candidates = if let Some(w) = writes {
        let units = steps.checked_add(31)? / 32;
        if units > w {
            units
        } else {
            w
        }
    } else {
        steps
    };
    let visits = candidates.checked_add(s.domain.buffers.len())?;
    let width = candidates.checked_add(s.math.nodes.len())?.checked_add(l.shared_regions.len())?;
    let mut work = visits.checked_mul(width)?;
    // The product already charges candidates * (buffers + regions).
    // Access checks and shared-symbol lookups scan declarations per lane,
    // so restore the difference for every fetch, including loop iterations.
    if candidates < steps {
        let declarations = s.domain.buffers.len().checked_add(l.shared_regions.len())?;
        work = work.checked_add((steps - candidates).checked_mul(declarations)?)?;
    }
    if work <= WORK_LIMIT {
        Some(visits)
    } else {
        None
    }
}

// Count the entry and all preceding declarations, including parameter/shared
// collisions. Bound repeated output of the same symbol independently.
fn charge_name(left: &mut usize, uses: usize, prior: usize, len: usize) -> bool {
    let Some(chars) = uses.checked_mul(len) else { return false };
    let Some(width) = len.checked_add(1) else { return false };
    let Some(n) = prior.checked_add(1) else { return false };
    let Some(cost) = n.checked_mul(width) else { return false };
    if chars > WORK_LIMIT || cost > *left {
        return false;
    }
    *left -= cost;
    true
}

fn capacity(
    s: &OpSpec,
    shape: &body::Shape,
    l: &CoreLaunch,
    threads: u64,
    replay: ReplayPlan,
) -> (out: Result<(usize, usize), Limit>) {
    if threads > WORK_LIMIT as u64 {
        return Err(Limit::Projection);
    }
    let Some(steps) = shape.lines.checked_mul(threads as usize) else {
        return Err(Limit::Projection);
    };
    let writes = match shape.stores_per_lane {
        Some(stores) if shape.joint && l.block[0] % 32 == 0 => {
            let Some(total) = stores.checked_mul(threads as usize) else {
                return Err(Limit::Projection);
            };
            Some(total)
        },
        _ => None,
    };
    let charged = match replay {
        ReplayPlan::Enumerate => steps,
        // Output-to-store and store-to-definition scans share a quadratic
        // budget with the actual walk, independently of the coordinate extent.
        ReplayPlan::Indexed => {
            let n = s.math.outputs.len();
            let Some(count) = steps.checked_add(n) else { return Err(Limit::Projection) };
            let Some(total) = count.checked_add(n) else { return Err(Limit::Projection) };
            total
        },
    };
    let Some(static_visits) = visits(s, l, charged, writes) else {
        return Err(Limit::Projection);
    };
    // Name expansion retains the original, uncompressed declaration charge.
    let Some(name_uses) = steps.checked_add(s.domain.buffers.len()) else {
        return Err(Limit::Projection);
    };
    let mut i = 0;
    let mut comparisons_left = WORK_LIMIT;
    while i < l.params.len()
        invariant
            i <= l.params.len(),
        decreases l.params.len() - i,
    {
        if !charge_name(&mut comparisons_left, name_uses, i, l.params[i].name.len()) {
            return Err(Limit::Parameter { index: i });
        }
        i += 1;
    }
    let mut j = 0;
    while j < l.shared_regions.len()
        invariant
            j <= l.shared_regions.len(),
        decreases l.shared_regions.len() - j,
    {
        let Some(prior) = l.params.len().checked_add(j) else {
            return Err(Limit::Shared { index: j });
        };
        if !charge_name(&mut comparisons_left, name_uses, prior, l.shared_regions[j].name.len()) {
            return Err(Limit::Shared { index: j });
        }
        j += 1;
    }
    if !shape.cyclic {
        return Ok((steps, static_visits));
    }
    // Work is monotone in the number of fetches. Determine the largest
    // admissible count without executing a loop, even for a hostile bound.

    let mut lo = steps;
    let mut hi = WORK_LIMIT;
    let mut cells = static_visits;
    while lo < hi
        invariant
            hi <= WORK_LIMIT,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2 + 1;
        if let Some(allowed) = visits(s, l, mid, writes) {
            cells = allowed;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok((lo, cells))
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
    SymbolicDomain(symbolic_domain::SymbolicDomainError),
    UnsupportedDomain,
    UnsupportedLabels,
    Lower(LowerError),
}

/// Work representation selected before lowering; never a proof of execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayPlan {
    Enumerate,
    Indexed,
}

/// Decoded inputs and their derived views. This is ordinary data, not a verdict.
pub struct Prepared {
    pub replay: ReplayPlan,
    /// Actual declared threads, including on the non-enumerating path.
    pub threads: u64,
    /// Fetches of the selected representation, including Ret and control flow.
    pub fetch_limit: usize,
    pub jumps: control::Table,
    /// Maximum cells for a separate all-output definedness check.
    pub max_cells: usize,
    /// Source ordinals and physical PCs immediately after top-level regions.
    pub shifts: Vec<(usize, usize)>,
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
        &&& static_vectors(&self.contract)
        &&& kernel_abi_valid(&self.contract, &self.program, &self.launch)
        &&& grid_geometry(&self.launch)
        &&& self.threads == grid_threads(&self.launch)
        &&& grid_register_budget(&self.program, &self.launch)
        &&& kernel_program_valid(&self.program, &self.launch)
        &&& spec_ast_refines_program(self.launch, self.program, self.module)
        &&& self.module.lines@ == kernel_lines(&self.program)
        &&& self.jumps.bound(self.module.lines@)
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
    if matches!(vector_domain(&contract), VectorDomain::Unsupported) {
        if (!contract.domain.dims.is_empty() || !contract.domain.scalars.is_empty())
            && contract.domain.constraints.is_empty() {
            if let Err(e) = symbolic_domain::check_symbolic_submission(
                &contract,
                &program,
                &launch,
            ) {
                return Err(PrepareError::SymbolicDomain(e));
            }
        }
        return Err(PrepareError::UnsupportedDomain);
    }
    let threads = match threads(&launch) {
        Ok(n) => n,
        Err(e) => return Err(PrepareError::Lower(e)),
    };
    let shape = match body::check(&program, &launch) {
        Ok(shape) => shape,
        Err(e) => return Err(PrepareError::Lower(e)),
    };
    let (replay, (fetch_limit, max_cells)) = match capacity(
        &contract,
        &shape,
        &launch,
        threads,
        ReplayPlan::Enumerate,
    ) {
        Ok(n) => (ReplayPlan::Enumerate, n),
        // One walk proves every coordinate, with one store per output.
        // There is no fallback to an undercharged enumerating execution.
        Err(Limit::Projection) if threads > 1 && threads <= 4294967296 && !shape.joint
            && !contract.math.outputs.is_empty()
            && matches!(shape.stores_per_lane, Some(n) if n == contract.math.outputs.len()) => {
            match capacity(&contract, &shape, &launch, 1, ReplayPlan::Indexed) {
                Ok(n) => (ReplayPlan::Indexed, n),
                Err(limit) => return Err(PrepareError::WorkLimit(limit)),
            }
        },
        Err(limit) => return Err(PrepareError::WorkLimit(limit)),
    };
    let (module, ptx) = match lower(&contract, &program, &launch) {
        Ok(pair) => pair,
        Err(e) => return Err(PrepareError::Lower(e)),
    };
    let Some(jumps) = control::build(&module.lines) else {
        return Err(PrepareError::UnsupportedLabels);
    };
    if !launch.shared_regions.is_empty() && !jumps.cta() {
        return Err(PrepareError::Lower(LowerError::UnsupportedSharedMemory));
    }
    Ok(
        Prepared {
            replay,
            threads,
            jumps,
            fetch_limit,
            max_cells,
            shifts: shape.shifts,
            contract,
            program,
            launch,
            outputs,
            module,
            ptx,
        },
    )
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
        Storage, TolerancePolicy, ValueId,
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
                    frozen.fetch_limit,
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
            let k = prepare(&a, &p, &b).unwrap();
            replay::replay(
                &mut guidance::Guide::empty(),
                &k,
                replay::unit_coords(),
                k.fetch_limit,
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

    #[test]
    fn widening_requires_declared_scratch_and_an_aligned_input_cell() {
        use crate::{verify, Pending, Verdict};
        let (mut s, l) = inputs(TargetArch::Sm120);
        s.domain.buffers[0].dtype = Storage::Bf16;
        s.numerics.mode = Mode::ExactAlgebraic;
        s.numerics.default_tolerance = Some(bounded(-24));
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let make = |offset| {
            program(vec![
                LoadParamU64 {
                    dst_rd: RD,
                    param_id: 0,
                },
                AddU64Imm {
                    dst_rd: RD,
                    lhs_rd: RD,
                    imm64: offset,
                },
                LdGlobalBf16ToF32 {
                    dst_f: F,
                    addr_rd: RD,
                    tmp_h: Reg16 { id: 0 },
                },
                LoadParamU64 {
                    dst_rd: RD,
                    param_id: 1,
                },
                StGlobalF32 {
                    addr_rd: RD,
                    val_f: F,
                },
            ])
        };
        let mut p = make(0);
        assert!(matches!(
            verify(&sb, &freeze_program(&p).unwrap(), &lb, None).verdict,
            Verdict::Invalid(PrepareError::Lower(LowerError::Operand(OperandError {
                site_id: 102,
                code: OperandIssue::InvalidRegisterIndex,
            })))
        ));
        p.reg_h_count = 1;
        let pb = freeze_program(&p).unwrap();
        let Verdict::Pass(k) = verify(&sb, &pb, &lb, None).verdict else {
            panic!("exact BF16 widening should preserve the input");
        };
        assert_eq!(k.emit(), verikernel_format::encode_ptx(&l, &p).unwrap());
        let mut prepared = prepare(&sb, &pb, &lb).unwrap();
        prepared.program.reg_h_count = 0;
        assert!(matches!(
            replay::replay(
                &mut guidance::Guide::empty(),
                &prepared,
                replay::unit_coords(),
                prepared.fetch_limit
            ),
            Err(replay::Stop::Memory { pc: 2 })
        ));
        let mut odd = make(1);
        odd.reg_h_count = 1;
        assert!(matches!(
            verify(&sb, &freeze_program(&odd).unwrap(), &lb, None).verdict,
            Verdict::Inconclusive(Pending::Execution(replay::Stop::Memory { pc: 2 }))
        ));
    }

    #[test]
    fn low_half_of_a_wide_store_is_not_a_bf16_result() {
        use crate::{verify, Pending, Verdict};
        let (mut s, l) = inputs(TargetArch::Sm90a);
        s.domain.buffers[1].dtype = Storage::Bf16;
        s.math.nodes[1] = Expr::RealLit {
            real_val: CoreDy { m: 0, e: 0 },
        };
        s.numerics.mode = Mode::ExactAlgebraic;
        s.numerics.default_tolerance = Some(bounded(-24));
        let lb = freeze_launch(&l).unwrap();
        let make = |bits, store| {
            let mut p = program(vec![
                LoadParamU64 {
                    dst_rd: RD,
                    param_id: 1,
                },
                MovF32 {
                    dst_f: F,
                    src_f32: F32Operand::Bits { bits },
                },
                store,
            ]);
            p.reg_h_count = 1;
            freeze_program(&p).unwrap()
        };
        let sb = freeze_spec(&s).unwrap();
        // The low half encodes zero, but the instruction writes four bytes, not two.
        let wide = make(
            0x3f80_0000,
            StGlobalF32 {
                addr_rd: RD,
                val_f: F,
            },
        );
        assert!(matches!(
            verify(&sb, &wide, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Execution(replay::Stop::Memory { pc: 2 }))
        ));
        let narrow = |bits| {
            make(
                bits,
                StGlobalF32AsBf16 {
                    addr_rd: RD,
                    tmp_h: Reg16 { id: 0 },
                    val_f: F,
                },
            )
        };
        let zero = narrow(0);
        assert!(matches!(
            verify(&sb, &zero, &lb, None).verdict,
            Verdict::Pass(_)
        ));
        assert!(matches!(
            verify(&sb, &narrow(0x3f80_0000), &lb, None).verdict,
            Verdict::Inconclusive(Pending::Output(outputs::Issue::Mismatch {
                mismatch: compare::Mismatch::IdealMismatch,
                ..
            }))
        ));
        let mut prepared = prepare(&sb, &zero, &lb).unwrap();
        prepared.program.reg_h_count = 0;
        assert!(matches!(
            replay::replay(
                &mut guidance::Guide::empty(),
                &prepared,
                replay::unit_coords(),
                prepared.fetch_limit
            ),
            Err(replay::Stop::Memory { pc: 2 })
        ));
        s.effects.access[1] = Access::InOut;
        s.effects.null_slot_protected[1] = true;
        assert!(matches!(
            verify(&freeze_spec(&s).unwrap(), &zero, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Execution(replay::Stop::Memory { pc: 2 }))
        ));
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
    fn explicit_rn_instructions_keep_their_own_rounding_and_output_definition() {
        use crate::{verify, Verdict, Violation};
        use verikernel_format::hint::{Hints, Represents};
        use verimath_model::CoreValueRange;

        let b = RegF32 { id: 1 };
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            // The second store consumes x + half an ulp or x / 2. The first
            // still observes x; neither the hint nor an alias may retarget it.
            for (bits, op) in [
                (
                    0x3380_0000,
                    AddRnF32 {
                        dst_f: F,
                        lhs_f: F,
                        rhs_f32: F32Operand::Bits { bits: 0x3380_0000 },
                    },
                ),
                (
                    0x3380_0000,
                    AddRnF32 {
                        dst_f: F,
                        lhs_f: b,
                        rhs_f32: F32Operand::Reg { reg: F },
                    },
                ),
                (
                    0xb380_0000,
                    SubRnF32 {
                        dst_f: F,
                        lhs_f: F,
                        rhs_f: b,
                    },
                ),
                (
                    0x3f00_0000,
                    MulRnF32 {
                        dst_f: F,
                        lhs_f: F,
                        rhs_f32: F32Operand::Bits { bits: 0x3f00_0000 },
                    },
                ),
                (
                    0x3f00_0000,
                    MulRnF32 {
                        dst_f: F,
                        lhs_f: b,
                        rhs_f32: F32Operand::Reg { reg: F },
                    },
                ),
            ] {
                let (mut s, mut p, l) = affine_pair(arch, bits);
                let multiply = matches!(op, MulRnF32 { .. });
                if multiply {
                    s.domain.buffers[0].value_range = Some(CoreValueRange {
                        lo: CoreDy { m: -1, e: 0 },
                        hi: CoreDy { m: 1, e: 0 },
                    });
                    s.math.nodes[2] = Expr::RealLit {
                        real_val: CoreDy { m: 1, e: -1 },
                    };
                    s.math.nodes[3] = Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: ValueId { node: 1, output: 0 },
                        rhs: ValueId { node: 2, output: 0 },
                    };
                    s.numerics.output_tolerance[2] = Some(bounded(-20));
                }
                p.body[9] = KernelStmt::Inst {
                    site_id: 109,
                    inst: op,
                };
                let sb = freeze_spec(&s).unwrap();
                let pb = freeze_program(&p).unwrap();
                let lb = freeze_launch(&l).unwrap();
                let hints = Hints {
                    contract: &sb,
                    program: &pb,
                    launch: &lb,
                    observations: &[Represents {
                        statement: 9,
                        result: F,
                        value: s.math.outputs[0].body,
                        index: 0,
                    }],
                    scoped: &[],
                    reads_from: &[],
                    tracks: &[],
                };
                let ptx = verikernel_format::encode_ptx(&l, &p).unwrap();
                for advice in [None, Some(&hints)] {
                    let report = verify(&sb, &pb, &lb, advice);
                    let Verdict::Pass(k) = report.verdict else {
                        panic!("valid RN transfer with {bits:#x} on {arch:?}")
                    };
                    assert_eq!(k.emit(), ptx);
                    assert_eq!(report.work.reused, u64::from(advice.is_some()));
                }
                if !multiply {
                    s.numerics.output_tolerance[2] = Some(bounded(-25));
                    let tight = freeze_spec(&s).unwrap();
                    assert!(matches!(
                        verify(&tight, &pb, &lb, None).verdict,
                        Verdict::Fail(Violation::NoWordAtOne {
                            cell: Cell {
                                buffer: 2,
                                index: 0
                            },
                            ..
                        })
                    ));
                }
            }
        }
    }

    #[test]
    fn max_orders_ideals_even_when_the_words_tie() {
        use crate::{verify, Pending, Verdict, Violation};
        use verikernel_format::hint::{Hints, Represents};
        use verimath_model::CoreValueRange;

        let a = RegF32 { id: 0 };
        let b = RegF32 { id: 1 };
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            for (lhs_f, rhs_f) in [(a, F), (F, a)] {
                let (mut s, mut p, l) = affine_pair(arch, 0x3380_0000);
                let lb = freeze_launch(&l).unwrap();
                p.body.insert(
                    10,
                    KernelStmt::Inst {
                        site_id: 200,
                        inst: MaxF32 {
                            dst_f: F,
                            lhs_f,
                            rhs_f,
                        },
                    },
                );
                enum Expected {
                    Larger,
                    Smaller,
                    Tight,
                    Crossing,
                }
                use Expected::*;
                let check = |s: &OpSpec, p: &KernelProgram, expected: Expected| {
                    let sb = freeze_spec(s).unwrap();
                    let pb = freeze_program(p).unwrap();
                    let hints = Hints {
                        contract: &sb,
                        program: &pb,
                        launch: &lb,
                        observations: &[Represents {
                            statement: 10,
                            result: F,
                            value: s.math.outputs[0].body,
                            index: 0,
                        }],
                        scoped: &[],
                        reads_from: &[],
                        tracks: &[],
                    };
                    for advice in [None, Some(&hints)] {
                        let verdict = verify(&sb, &pb, &lb, advice).verdict;
                        match expected {
                            Larger => assert!(matches!(verdict, Verdict::Pass(_))),
                            Smaller => assert!(matches!(
                                verdict,
                                Verdict::Fail(Violation::IdealAtZero { output: 0, .. })
                            )),
                            Tight => assert!(matches!(
                                verdict,
                                Verdict::Fail(Violation::NoWordAtOne { output: 0, .. })
                            )),
                            Crossing => assert!(matches!(
                                verdict,
                                Verdict::Inconclusive(Pending::Execution(replay::Stop::Float {
                                    pc: 10
                                }))
                            )),
                        }
                    }
                };
                // 1 and RN(1 + 2^-24) both encode +1, for every input.
                p.body[9] = KernelStmt::Inst {
                    site_id: 109,
                    inst: AddRnF32 {
                        dst_f: F,
                        lhs_f: a,
                        rhs_f32: F32Operand::Reg { reg: b },
                    },
                };
                let (mut constant, _, _) = affine_pair(arch, 0x3380_0000);
                constant.math.nodes[3] = Expr::RealLit {
                    real_val: CoreDy {
                        m: 16777217,
                        e: -24,
                    },
                };
                check(&constant, &p, Larger);
                constant.math.nodes[3] = Expr::RealLit {
                    real_val: CoreDy { m: 1, e: 0 },
                };
                check(&constant, &p, Smaller);

                // x + 2^-24 crosses 1 but is always above x.
                p.body[9] = KernelStmt::Inst {
                    site_id: 109,
                    inst: AddRnF32 {
                        dst_f: F,
                        lhs_f: F,
                        rhs_f32: F32Operand::Reg { reg: b },
                    },
                };
                check(&s, &p, Crossing);
                p.body[7] = KernelStmt::Inst {
                    site_id: 107,
                    inst: MovF32 {
                        dst_f: a,
                        src_f32: F32Operand::Reg { reg: F },
                    },
                };
                check(&s, &p, Larger);
                s.numerics.output_tolerance[2] = Some(bounded(-25));
                check(&s, &p, Tight);
                s.numerics.output_tolerance[2] = None;
                s.domain.buffers[0].value_range = Some(CoreValueRange {
                    lo: CoreDy { m: -1, e: 0 },
                    hi: CoreDy { m: 1, e: 0 },
                });
                p.body[7] = KernelStmt::Inst {
                    site_id: 107,
                    inst: MovF32 {
                        dst_f: a,
                        src_f32: F32Operand::Bits { bits: 0xc080_0000 },
                    },
                };
                check(&s, &p, Larger);
            }
        }
    }

    #[test]
    fn explicit_rn_distinguishes_undefined_overflow_and_bad_source_ids() {
        use crate::{verify, Pending, Verdict};
        let (s, l) = inputs(TargetArch::Sm90a);
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let frame = |op| {
            freeze_program(&program(vec![
                MovF32 {
                    dst_f: F,
                    src_f32: F32Operand::Bits { bits: 0x7f7f_ffff },
                },
                op,
            ]))
            .unwrap()
        };
        let bad = RegF32 { id: 3 };
        for (dst_f, lhs_f, rhs_f) in [(bad, F, F), (F, bad, F), (F, F, bad)] {
            assert!(matches!(
                verify(
                    &sb,
                    &frame(MaxF32 {
                        dst_f,
                        lhs_f,
                        rhs_f
                    }),
                    &lb,
                    None
                )
                .verdict,
                Verdict::Invalid(PrepareError::Lower(LowerError::Operand(OperandError {
                    site_id: 101,
                    code: OperandIssue::InvalidRegisterIndex
                })))
            ));
        }
        for op in [
            MaxF32 {
                dst_f: F,
                lhs_f: F,
                rhs_f: RegF32 { id: 1 },
            },
            MaxF32 {
                dst_f: F,
                lhs_f: RegF32 { id: 1 },
                rhs_f: F,
            },
            SubRnF32 {
                dst_f: F,
                lhs_f: F,
                rhs_f: RegF32 { id: 1 },
            },
            MulRnF32 {
                dst_f: F,
                lhs_f: F,
                rhs_f32: F32Operand::Bits { bits: 0x4000_0000 },
            },
            AddRnF32 {
                dst_f: F,
                lhs_f: F,
                rhs_f32: F32Operand::Bits { bits: 0x7f80_0000 },
            },
        ] {
            assert!(matches!(
                verify(&sb, &frame(op), &lb, None).verdict,
                Verdict::Inconclusive(Pending::Execution(replay::Stop::Float { pc: 1 }))
            ));
        }
        assert!(matches!(
            verify(
                &sb,
                &frame(MulRnF32 {
                    dst_f: F,
                    lhs_f: F,
                    rhs_f32: F32Operand::Reg {
                        reg: RegF32 { id: 3 }
                    }
                }),
                &lb,
                None
            )
            .verdict,
            Verdict::Invalid(PrepareError::Lower(LowerError::Operand(OperandError {
                site_id: 101,
                code: OperandIssue::InvalidRegisterIndex
            })))
        ));
    }

    #[test]
    fn classify_truncation_limits_unsupported_transfers_and_bitwise_rounding() {
        use crate::{verify, Pending, Verdict};
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let load = ReadSpecial {
            dst_r: R,
            reg: SpecialReg::TidX,
        };
        let min = MinU32 {
            dst_r: R,
            lhs_r: R,
            rhs_r: R,
        };
        let pb = freeze_program(&program(vec![load, min])).unwrap();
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
                scoped: &[],
                reads_from: &[],
                tracks: &[],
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
            scoped: &[],
            reads_from: &[],
            tracks: &[],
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
            scoped: &[],
            reads_from: &[],
            tracks: &[],
        };
        assert!(matches!(
            verify(&tight, &pb, &lb, Some(&strict)).verdict,
            Verdict::Fail(Violation::NoWordAtOne { output: 0, .. })
        ));
    }

    fn protected_outputs(count: u32) -> (OpSpec, CoreLaunch) {
        let (mut s, mut l) = inputs(TargetArch::Sm90);
        s.domain.buffers = (0..count).map(|_| buffer()).collect();
        s.effects.access = vec![Access::InOut; count as usize];
        s.effects.null_slot_protected = vec![true; count as usize];
        s.numerics.mode = Mode::ExactAlgebraic;
        s.numerics.default_tolerance = Some(bounded(-24));
        s.numerics.output_tolerance = vec![None; count as usize];
        l.params = (0..count)
            .map(|i| CoreParamDecl {
                param_id: i,
                name: format!("x{i}").into_bytes(),
                kind: CoreParamKind::Ptr { buf_id: i },
            })
            .collect();
        s.math.outputs.clear();
        (s, l)
    }

    #[test]
    fn an_early_hint_cannot_buy_a_costlier_prefix_and_starve_the_tail() {
        use crate::{verify, Verdict};
        use verikernel_format::hint::{Hints, Represents};
        let id = |node| ValueId { node, output: 0 };
        let pb = freeze_program(&program(vec![
            LoadParamU64 {
                dst_rd: RD,
                param_id: 1,
            },
            LdGlobalF32 {
                dst_f: F,
                addr_rd: RD,
            },
        ]))
        .unwrap();
        for nested in [false, true] {
            let (mut s, l) = protected_outputs(4);
            let lb = freeze_launch(&l).unwrap();
            for buf in 1..4 {
                s.math.nodes.push(Expr::Coord { axis: 0 });
                s.math.nodes.push(Expr::Read {
                    buf,
                    index: id(2 * buf),
                });
            }
            // Leave 12 baseline visits after projecting y. With a shortcut
            // for y, the extra slack would pay for z's entire flat prefix.
            let trips = if nested { 16_777_177 } else { 16_777_195 };
            s.math.nodes.extend([
                Expr::IntLit { int_val: 0 },
                Expr::IntLit { int_val: trips },
                Expr::Local { depth: 0 },
                Expr::Local { depth: 1 },
                Expr::Fold {
                    init: id(1),
                    lo: id(8),
                    hi: id(9),
                    step: id(11),
                },
                Expr::RealLit {
                    real_val: CoreDy { m: 0, e: 0 },
                },
            ]);
            let y = if nested {
                // A pointwise parent with a scoped child pays both charges:
                // 16 flat nodes then 6 visits to y.at(0) + 0.
                s.math.nodes.extend([
                    Expr::At {
                        value: id(3),
                        extent: 1,
                        index: id(8),
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Add,
                        lhs: id(14),
                        rhs: id(13),
                    },
                ]);
                id(15)
            } else {
                id(3)
            };
            let z = id(s.math.nodes.len() as u32);
            s.math.nodes.push(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: id(5),
                rhs: id(13),
            });
            s.math.outputs = [id(12), y, z, id(7)]
                .into_iter()
                .enumerate()
                .map(|(target, body)| OutputDef {
                    target: target as u32,
                    body,
                })
                .collect();
            let sb = freeze_spec(&s).unwrap();
            let hints = Hints {
                contract: &sb,
                program: &pb,
                launch: &lb,
                observations: &[Represents {
                    statement: 1,
                    result: F,
                    value: y,
                    index: 0,
                }],
                scoped: &[],
                reads_from: &[],
                tracks: &[],
            };
            let plain = verify(&sb, &pb, &lb, None);
            let guided = verify(&sb, &pb, &lb, Some(&hints));
            let Verdict::Pass(a) = plain.verdict else {
                panic!("baseline: {:?}", plain.work)
            };
            let Verdict::Pass(b) = guided.verdict else {
                panic!("guided: {:?}", guided.work)
            };
            assert_eq!(a.emit(), b.emit());
            assert_eq!(plain.work.dense_nodes, if nested { 24 } else { 12 });
            assert_eq!((guided.work.dense_nodes, guided.work.reused), (8, 1));
            assert_eq!(guided.work.expanded_nodes, trips as u64 + 9);
        }
    }

    #[test]
    fn a_late_mismatch_does_not_reproject_the_valid_prefix() {
        use truth::Violation;
        use verdict::{verify, Verdict};
        let (mut s, l) = protected_outputs(512);
        let id = |node| ValueId { node, output: 0 };
        s.math.nodes = vec![Expr::Coord { axis: 0 }, Expr::IntLit { int_val: 0 }];
        for i in 0..30_000 {
            s.math.nodes.push(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: id(if i == 0 { 0 } else { i + 1 }),
                rhs: id(1),
            });
        }
        for target in 0..512 {
            let body = id(s.math.nodes.len() as u32);
            s.math.nodes.push(if target == 511 {
                Expr::RealLit {
                    real_val: CoreDy { m: 1, e: 0 },
                }
            } else {
                Expr::Read {
                    buf: target,
                    index: id(30_001),
                }
            });
            s.math.outputs.push(OutputDef { target, body });
        }
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(vec![])).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let report = verify(&sb, &pb, &lb, None);
        assert!(matches!(
            report.verdict,
            Verdict::Fail(Violation::IdealAtZero {
                output: 511,
                cell: Cell {
                    buffer: 511,
                    index: 0
                },
                ..
            })
        ));
        assert_eq!(report.work.dense_nodes, (30_003..=30_514).sum::<u64>());
        assert_eq!(report.work.expanded_nodes, 0);
    }

    #[test]
    fn remaining_outputs_must_be_defined_before_reporting_a_witness() {
        use verdict::{verify, Pending, Verdict};
        let (mut s, l) = protected_outputs(2);
        let id = |node| ValueId { node, output: 0 };
        s.math.nodes.push(Expr::RealLit {
            real_val: CoreDy { m: 1, e: 0 },
        });
        s.math.nodes.push(Expr::IntLit { int_val: 1 });
        s.math.nodes.push(Expr::At {
            value: id(1),
            extent: 1,
            index: id(3),
        });
        s.math.outputs = vec![
            OutputDef {
                target: 1,
                body: id(4),
            },
            OutputDef {
                target: 0,
                body: id(2),
            },
        ];
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(vec![])).unwrap();
        let lb = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Output(outputs::Issue::Mismatch {
                cell: Cell {
                    buffer: 0,
                    index: 0
                },
                ..
            }))
        ));
    }

    #[test]
    fn an_indexed_identity_fold_can_spend_the_exact_projection_budget() {
        use verdict::{verify, Verdict};
        let (mut s, l) = protected_outputs(1);
        let id = |node| ValueId { node, output: 0 };
        s.math.nodes.extend([
            Expr::IntLit { int_val: 0 },
            Expr::IntLit {
                int_val: 16_777_209,
            },
            Expr::Local { depth: 1 },
            Expr::Fold {
                init: id(1),
                lo: id(2),
                hi: id(3),
                step: id(4),
            },
            Expr::At {
                value: id(5),
                extent: 1,
                index: id(2),
            },
        ]);
        s.math.outputs.push(OutputDef {
            target: 0,
            body: id(6),
        });
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(vec![])).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let report = verify(&sb, &pb, &lb, None);
        assert!(matches!(report.verdict, Verdict::Pass(_)));
        assert_eq!(report.work.dense_nodes, 0);
        assert_eq!(report.work.expanded_nodes, WORK_LIMIT as u64);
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
            prepare(
                &freeze_spec(&s).unwrap(),
                &freeze_program(&p).unwrap(),
                &freeze_launch(&l).unwrap()
            )
            .err(),
            Some(PrepareError::UnsupportedDomain)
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
            let p = program(vec![
                LoadParamU64 {
                    dst_rd: RD,
                    param_id: 0,
                },
                inst,
            ]);
            body::check(&p, &l)?;
            lower(&s, &p, &l)
        };
        assert_eq!(
            check(BarSync),
            Err(LowerError::UnsupportedBlock { axis: 0 })
        );
        assert_eq!(
            check(BulkCommitGroup),
            Err(LowerError::UnsupportedOpcode { site_id: 101 })
        );
        assert_eq!(
            check(Ex2ApproxF32 {
                dst_f: F,
                src_f: F,
                ftz: false
            }),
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
            Err(LowerError::Operand(OperandError {
                site_id: 91,
                code: OperandIssue::InvalidRegisterIndex,
            }))
        );
    }

    fn counted(start: u32, end: u32, step: u32, body: Vec<KernelStmt>) -> KernelProgram {
        let limit = Reg32 { id: 1 };
        let mut p = program(vec![
            MovU32 {
                dst_r: R,
                src_u32: U32Operand::Imm { val: start },
            },
            MovU32 {
                dst_r: limit,
                src_u32: U32Operand::Imm { val: end },
            },
        ]);
        p.reg_r_count = 2;
        p.reg_p_count = 1;
        p.body.push(KernelStmt::WhileLtU32 {
            site_id: 90,
            iv: R,
            limit,
            step,
            cond_pred: Pred { id: 0 },
            loop_state_u32: vec![],
            loop_state_f32: vec![],
            body,
        });
        p
    }

    #[test]
    fn long_joint_copy_charges_all_lanes_but_projects_one_write_each() {
        use crate::{verify, Verdict};
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 128;
        for b in &mut s.domain.buffers {
            b.shape[0] = Extent::Const { val: 128 };
        }
        s.numerics.mode = Mode::ExactAlgebraic;
        s.numerics.default_tolerance = Some(TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 0, e: 0 },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        });
        let mut insts = vec![
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::TidX,
            },
            MulWideU32 {
                dst_rd: TMP,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            LoadParamU64 {
                dst_rd: RD,
                param_id: 0,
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
        ];
        // Each pair of exchanges restores the original lane's value.
        insts.extend((0..32).map(|_| ShflSyncBflyF32 {
            dst_f: F,
            src_f: F,
            offset: 1,
            clamp: 31,
            membermask: u32::MAX,
        }));
        insts.extend([
            LoadParamU64 {
                dst_rd: RD,
                param_id: 1,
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
        let (sb, pb, lb) = (
            freeze_spec(&s).unwrap(),
            freeze_program(&program(insts)).unwrap(),
            freeze_launch(&l).unwrap(),
        );
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Pass(_)
        ));
        let mut k = prepare(&sb, &pb, &lb).unwrap();
        assert_eq!(k.fetch_limit, 128 * 41);
        k.fetch_limit -= 1;
        assert_eq!(
            ledger::group::collect(&mut guidance::Guide::empty(), &k).err(),
            Some(ledger::Error::Replay {
                thread: 96,
                stop: replay::Stop::Budget { pc: 40, steps: 40 }
            })
        );
        l.block[0] = 127;
        assert_eq!(
            prepare(&sb, &pb, &freeze_launch(&l).unwrap()).err(),
            Some(PrepareError::WorkLimit(Limit::Projection))
        );
    }

    #[test]
    fn joint_projection_counts_both_arms_and_never_discounts_loop_stores() {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 128;
        let (sb, lb) = (freeze_spec(&s).unwrap(), freeze_launch(&l).unwrap());
        let run = |p: &KernelProgram| prepare(&sb, &freeze_program(p).unwrap(), &lb);
        let rejected = Some(PrepareError::WorkLimit(Limit::Projection));
        let stores = |start| {
            (start..start + 16)
                .map(|site_id| KernelStmt::Inst {
                    site_id,
                    inst: StGlobalF32 {
                        addr_rd: RD,
                        val_f: F,
                    },
                })
                .collect()
        };
        let mut heavy = program(vec![BarSync]);
        heavy.reg_p_count = 1;
        heavy.body.push(KernelStmt::If {
            site_id: 99,
            cond: Pred { id: 0 },
            then_body: stores(1),
            else_body: stores(17),
        });
        assert_eq!(run(&heavy).err(), rejected);
        let huge = program((0..1024).map(|_| BarSync).collect());
        assert_eq!(run(&huge).err(), rejected);

        // A dead collective still selects joint replay. A single store
        // nested under the same zero-trip loop must restore the old limit.
        let body = (0..32)
            .map(|site_id| KernelStmt::Inst {
                site_id,
                inst: BarSync,
            })
            .collect();
        let mut p = counted(0, 0, 1, body);
        let k = run(&p).unwrap();
        // Two buffers and two nodes: one projection per warp unit,
        // but both declarations are checked on every lane fetch.
        let cost = |fetches: usize| {
            let units = fetches.div_ceil(32);
            units * units + 2 * units + 4 + 2 * fetches
        };
        assert!(cost(k.fetch_limit) <= WORK_LIMIT);
        assert!(cost(k.fetch_limit + 1) > WORK_LIMIT);
        let KernelStmt::WhileLtU32 { body, .. } = &mut p.body[2] else {
            panic!("expected a counted loop after the two initializers")
        };
        body.push(KernelStmt::If {
            site_id: 42,
            cond: Pred { id: 0 },
            then_body: vec![],
            else_body: vec![KernelStmt::Inst {
                site_id: 43,
                inst: StGlobalF32 {
                    addr_rd: RD,
                    val_f: F,
                },
            }],
        });
        assert_eq!(run(&p).err(), rejected);
    }

    #[test]
    fn joint_loads_charge_buffer_validation_for_every_lane() {
        let (mut s, mut l) = protected_outputs(1024);
        s.effects.access[1..].fill(Access::In);
        s.effects.null_slot_protected[1..].fill(false);
        s.math.outputs.push(OutputDef {
            target: 0,
            body: ValueId { node: 1, output: 0 },
        });
        l.block[0] = 32;
        let mut insts = vec![LoadParamU64 {
            dst_rd: RD,
            param_id: 1023,
        }];
        insts.extend((0..1024).map(|_| LdGlobalF32 {
            dst_f: F,
            addr_rd: RD,
        }));
        insts.push(ShflSyncBflyF32 {
            dst_f: F,
            src_f: F,
            offset: 1,
            clamp: 31,
            membermask: u32::MAX,
        });
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let run = |p: &KernelProgram| prepare(&sb, &freeze_program(p).unwrap(), &lb);
        let mut p = program(insts);
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::WorkLimit(Limit::Projection))
        );
        p.body.drain(2..1025);
        let k = run(&p).unwrap();
        ledger::group::collect(&mut guidance::Guide::empty(), &k).unwrap();
    }

    #[test]
    fn joint_shared_lookups_charge_lane_fetches_even_in_loops() {
        use verikernel_model::launch::{CoreSharedDecl, SharedElemKind};
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 32;
        l.static_smem_bytes = 1024 * 16;
        l.shared_regions = (0..1024)
            .map(|region_id| CoreSharedDecl {
                region_id,
                name: format!("s{region_id}").into_bytes(),
                count: 16,
                elem_kind: SharedElemKind::B8,
                elem_bytes: 1,
                align_bytes: 16,
                is_extern: false,
            })
            .collect();
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let run = |p: &KernelProgram| prepare(&sb, &freeze_program(p).unwrap(), &lb);
        let base = || SmemBase {
            dst_r: Reg32 { id: 2 },
            region_id: 1023,
        };
        let mut p = program((0..1024).map(|_| base()).collect());
        p.reg_r_count = 3;
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::WorkLimit(Limit::Projection))
        );
        let mut repeated = counted(
            0,
            1024,
            1,
            vec![KernelStmt::Inst {
                site_id: 42,
                inst: base(),
            }],
        );
        repeated.reg_r_count = 3;
        let k = run(&repeated).unwrap();
        assert!(k.fetch_limit > 4096 && k.fetch_limit * (1024 + 2) <= WORK_LIMIT);
        assert!(matches!(
            ledger::block::collect(&mut guidance::Guide::empty(), &k),
            Err(ledger::Error::Replay {
                thread: 0,
                stop: replay::Stop::Budget { .. }
            })
        ));
    }

    #[test]
    fn release_requires_the_same_dynamic_visit_from_both_warps() {
        use super::replay::Stop;
        use crate::{verify, Pending, Verdict};
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 64;
        let (s, l) = (freeze_spec(&s).unwrap(), freeze_launch(&l).unwrap());
        // Both warps visit the identical PC six times. The second starts at
        // one, so it tries to return while the first reaches its seventh visit.
        let mut p = counted(
            0,
            7,
            1,
            vec![KernelStmt::Inst {
                site_id: 736,
                inst: BarSync,
            }],
        );
        p.body[0] = KernelStmt::Inst {
            site_id: 100,
            inst: ReadSpecial {
                dst_r: R,
                reg: SpecialReg::TidX,
            },
        };
        p.body.insert(
            1,
            KernelStmt::Inst {
                site_id: 102,
                inst: ShrU32 {
                    dst_r: R,
                    src_r: R,
                    shift: 5,
                },
            },
        );
        let bad = freeze_program(&p).unwrap();
        let guard = prepare(&s, &bad, &l)
            .unwrap()
            .module
            .lines
            .iter()
            .position(|line| matches!(line, FlatPtxLine::BranchIf { .. }))
            .unwrap();
        assert!(matches!(
            verify(&s, &bad, &l, None).verdict,
            Verdict::Inconclusive(Pending::Warp {
                first_thread: 32,
                stop: Stop::Control { pc },
            }) if pc == guard
        ));
        p.body[1] = KernelStmt::Inst {
            site_id: 102,
            inst: ShrU32 {
                dst_r: R,
                src_r: R,
                shift: 6,
            },
        };
        let good = freeze_program(&p).unwrap();
        assert!(matches!(
            verify(&s, &good, &l, None).verdict,
            Verdict::Inconclusive(Pending::Coverage(coverage::Gap::Missing(_)))
        ));
    }

    #[test]
    fn shared_symbols_share_name_and_output_work_limits() {
        use crate::{verify, Pending, Verdict};
        use verikernel_model::launch::{CoreSharedDecl, SharedElemKind};
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 32;
        l.static_smem_bytes = 16;
        l.shared_regions.push(CoreSharedDecl {
            region_id: 7,
            name: vec![b's'; 131072],
            count: 16,
            elem_kind: SharedElemKind::B8,
            elem_bytes: 1,
            align_bytes: 16,
            is_extern: false,
        });
        let b = freeze_spec(&s).unwrap();
        let p = freeze_program(&program(
            (0..64)
                .map(|_| SmemBase {
                    dst_r: R,
                    region_id: 7,
                })
                .collect(),
        ))
        .unwrap();
        assert!(matches!(
            verify(&b, &p, &freeze_launch(&l).unwrap(), None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::WorkLimit(
                Limit::Shared { index: 0 }
            )))
        ));
        l.shared_regions[0].name = l.params[0].name.clone();
        let run = |l: &CoreLaunch, p: &[u8]| prepare(&b, p, &freeze_launch(l).unwrap()).err();
        assert_eq!(
            run(&l, &p),
            Some(PrepareError::Lower(LowerError::UnsupportedSharedMemory))
        );
        l.shared_regions[0].name = b"tile".to_vec();
        assert_eq!(run(&l, &p), None);
        let no_site = freeze_program(&program(vec![])).unwrap();
        assert_eq!(
            run(&l, &no_site),
            Some(PrepareError::Lower(LowerError::UnsupportedSharedMemory))
        );
    }

    #[test]
    fn zero_trip_loop_cannot_reference_an_undeclared_shared_symbol() {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 32;
        let p = counted(
            0,
            0,
            1,
            vec![KernelStmt::Inst {
                site_id: 736,
                inst: SmemBase {
                    dst_r: R,
                    region_id: 7,
                },
            }],
        );
        assert_eq!(
            validate_program_regs_and_arch(&p, &l),
            Err(OperandError {
                site_id: 736,
                code: OperandIssue::InvalidSharedDecl,
            })
        );
        assert_eq!(
            lower_and_encode_ptx(&l, &p).err(),
            Some(EmitError::UnknownRegionId)
        );
        let (s, p, l) = (
            freeze_spec(&s).unwrap(),
            freeze_program(&p).unwrap(),
            freeze_launch(&l).unwrap(),
        );
        let report = crate::verify(&s, &p, &l, None);
        assert!(matches!(
            report.verdict,
            crate::Verdict::Invalid(PrepareError::Lower(LowerError::Operand(OperandError {
                site_id: 736,
                code: OperandIssue::InvalidSharedDecl,
            })))
        ));
    }

    #[test]
    fn dynamic_return_and_faults_are_not_flat_line_counts() {
        use crate::{verify, Pending, Verdict, Violation};
        let (s, l) = inputs(TargetArch::Sm90a);
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let uninitialized_store = || {
            vec![KernelStmt::Inst {
                site_id: 39,
                inst: StGlobalF32 {
                    addr_rd: RD,
                    val_f: F,
                },
            }]
        };
        let pb = freeze_program(&counted(5, 5, 2, uninitialized_store())).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Fail(Violation::MissingStore {
                steps: 6,
                cell: Cell {
                    buffer: 1,
                    index: 0
                }
            })
        ));
        let pb = freeze_program(&counted(0, 5, 2, uninitialized_store())).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Execution(replay::Stop::Memory { pc: 5 }))
        ));
        let pb = freeze_program(&counted(
            0,
            5,
            2,
            vec![KernelStmt::Inst {
                site_id: 39,
                inst: MovF32 {
                    dst_f: F,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            }],
        ))
        .unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Fail(Violation::MissingStore { steps: 24, .. })
        ));
        let mut p = program(vec![]);
        p.reg_p_count = 1;
        p.body.push(KernelStmt::If {
            site_id: 7,
            cond: Pred { id: 0 },
            then_body: vec![],
            else_body: vec![],
        });
        let pb = freeze_program(&p).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Execution(replay::Stop::Control { pc: 0 }))
        ));
    }

    #[test]
    fn wrapping_or_overwritten_induction_does_not_imply_termination() {
        use crate::{verify, Pending, Verdict};
        let (s, l) = inputs(TargetArch::Sm120);
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let reset = KernelStmt::Inst {
            site_id: 75,
            inst: MovU32 {
                dst_r: R,
                src_u32: U32Operand::Imm { val: 0 },
            },
        };
        for p in [
            counted(1, 2, 1, vec![reset]),
            counted(u32::MAX - 1, u32::MAX, 2, vec![]),
        ] {
            let pb = freeze_program(&p).unwrap();
            let k = prepare(&sb, &pb, &lb).unwrap();
            assert!(matches!(verify(&sb, &pb, &lb, None).verdict,
                Verdict::Inconclusive(Pending::Execution(replay::Stop::Budget { steps, .. })) if steps == k.fetch_limit));
        }
        // Both threads fit separately, but one budget covers the launch.
        let mut grid = l;
        grid.block[0] = 2;
        let lb = freeze_launch(&grid).unwrap();
        let pb = freeze_program(&counted(0, 500, 1, vec![])).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Thread {
                thread: 1,
                stop: replay::Stop::Budget { .. }
            })
        ));
    }

    #[test]
    fn guarded_and_counted_regions_charge_all_lines_and_check_dead_operands() {
        let (s, l) = inputs(TargetArch::Sm90a);
        let mut p = program(vec![]);
        p.reg_p_count = 1;
        p.reg_r_count = 2;
        let inst = |site_id, val| KernelStmt::Inst {
            site_id,
            inst: MovF32 {
                dst_f: F,
                src_f32: F32Operand::Bits { bits: val },
            },
        };
        let count = |step, carry| KernelStmt::WhileLtU32 {
            site_id: 5,
            iv: R,
            limit: Reg32 { id: 1 },
            step,
            cond_pred: Pred { id: 0 },
            loop_state_u32: vec![],
            loop_state_f32: vec![RegF32 { id: carry }],
            body: vec![inst(43, 0x3f80_0000)],
        };
        let region = |inner| KernelStmt::If {
            site_id: 99,
            cond: Pred { id: 0 },
            then_body: vec![inst(8, 0)],
            else_body: vec![inner],
        };
        p.body = vec![region(count(1, 0)), inst(56, 0x4000_0000)];
        let sb = freeze_spec(&s).unwrap();
        let lb = freeze_launch(&l).unwrap();
        let run = |p: &KernelProgram| prepare(&sb, &freeze_program(p).unwrap(), &lb);
        let k = run(&p).unwrap();
        assert_eq!(k.shifts, [(1, 12)]);
        assert!(matches!(
            k.module.lines[12],
            FlatPtxLine::Inst {
                inst: MovF32 {
                    src_f32: F32Operand::Bits { bits: 0x4000_0000 },
                    ..
                }
            }
        ));
        assert_eq!(body::check(&p, &l).unwrap().lines, k.module.lines.len());
        p.body[0] = region(count(0, 0));
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::Lower(LowerError::Operand(OperandError {
                site_id: 5,
                code: OperandIssue::ZeroLoopStep,
            })))
        );
        p.body[0] = region(count(1, p.reg_f_count));
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::Lower(LowerError::Operand(OperandError {
                site_id: 5,
                code: OperandIssue::InvalidRegisterIndex,
            })))
        );
        p.body[0] = region(KernelStmt::Inst {
            site_id: 463,
            inst: BulkCommitGroup,
        });
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::Lower(LowerError::UnsupportedOpcode {
                site_id: 463
            }))
        );
        p.body[0] = region(KernelStmt::Inst {
            site_id: 349,
            inst: LoadParamU64 {
                dst_rd: RD,
                param_id: 8,
            },
        });
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::Lower(LowerError::InvalidParameterLoad {
                site_id: 349,
                param_id: 8
            }))
        );
        p.body[0] = KernelStmt::If {
            site_id: 59,
            cond: Pred { id: 0 },
            then_body: (0..4200).map(|i| inst(i, 0)).collect(),
            else_body: vec![],
        };
        assert_eq!(
            run(&p).err(),
            Some(PrepareError::WorkLimit(Limit::Projection))
        );
    }

    #[test]
    fn symbolic_bf16_dot_loop_verifies_o1_with_erasable_hints_and_rejects_twins() {
        use crate::{verify, Verdict};
        use verikernel_format::hint::{
            HintScope, Hints, Projection, ScopedRepresents, TargetSlice, Track, TrackBinding,
        };
        use verimath_model::opspec::ReduceKind;
        use verimath_model::CoreValueRange;

        let n_threads = 1024u64 * 64;
        let k_len = 128u32;
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let vid = |node: u32| ValueId { node, output: 0 };
        let bf16_buf = |len: u64, value_range| BufferDecl {
            dtype: Storage::Bf16,
            shape: vec![Extent::Const { val: len }],
            value_range,
            elem_invariant: None,
        };
        let s = OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                buffers: vec![
                    bf16_buf(n_threads * u64::from(k_len), range),
                    bf16_buf(n_threads * u64::from(k_len), range),
                    bf16_buf(n_threads, None),
                ],
                constraints: vec![],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::IntLit {
                        int_val: i64::from(k_len),
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: vid(0),
                        rhs: vid(1),
                    },
                    Expr::IntLit { int_val: 0 },
                    Expr::Local { depth: 0 },
                    Expr::Binary {
                        binary_op: BinaryOp::Add,
                        lhs: vid(2),
                        rhs: vid(4),
                    },
                    Expr::Read {
                        buf: 0,
                        index: vid(5),
                    },
                    Expr::Read {
                        buf: 1,
                        index: vid(5),
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: vid(6),
                        rhs: vid(7),
                    },
                    Expr::Reduce {
                        kind: ReduceKind::Sum,
                        lo: vid(3),
                        hi: vid(1),
                        body: vid(8),
                    },
                ],
                outputs: vec![OutputDef {
                    target: 2,
                    body: vid(9),
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: CoreDy { m: 1, e: 0 },
                    rel_tol: CoreDy { m: 0, e: 0 },
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None, None, None],
            },
            effects: Effects {
                access: vec![Access::In, Access::In, Access::Out],
                null_slot_protected: vec![false, false, false],
            },
        };
        let build_prog = |trip_bound: u32, byte_stride: u32| -> KernelProgram {
            let (cta, tid, t_r, row_r, iv, limit) = (
                Reg32 { id: 0 },
                Reg32 { id: 1 },
                Reg32 { id: 2 },
                Reg32 { id: 3 },
                Reg32 { id: 4 },
                Reg32 { id: 5 },
            );
            let (a_base, b_base, o_base, off, ptr_a, ptr_b) = (
                Reg64 { id: 0 },
                Reg64 { id: 1 },
                Reg64 { id: 2 },
                Reg64 { id: 3 },
                Reg64 { id: 4 },
                Reg64 { id: 5 },
            );
            let (acc, fa, fb) = (RegF32 { id: 0 }, RegF32 { id: 1 }, RegF32 { id: 2 });
            let (ha, hb) = (Reg16 { id: 0 }, Reg16 { id: 1 });
            let inst = |site_id, inst| KernelStmt::Inst { site_id, inst };
            let mut body: Vec<KernelStmt> = [
                ReadSpecial {
                    dst_r: cta,
                    reg: SpecialReg::CtaIdX,
                },
                ReadSpecial {
                    dst_r: tid,
                    reg: SpecialReg::TidX,
                },
                MadLoU32 {
                    dst_r: t_r,
                    a_r: cta,
                    b_u32: U32Operand::Imm { val: 64 },
                    c_r: tid,
                },
                MulLoU32 {
                    dst_r: row_r,
                    lhs_r: t_r,
                    rhs_u32: U32Operand::Imm { val: k_len },
                },
                MulWideU32 {
                    dst_rd: off,
                    lhs_r: row_r,
                    rhs_u32: U32Operand::Imm { val: 2 },
                },
                LoadParamU64 {
                    dst_rd: a_base,
                    param_id: 0,
                },
                AddU64 {
                    dst_rd: a_base,
                    lhs_rd: a_base,
                    rhs_rd: off,
                },
                LoadParamU64 {
                    dst_rd: b_base,
                    param_id: 1,
                },
                AddU64 {
                    dst_rd: b_base,
                    lhs_rd: b_base,
                    rhs_rd: off,
                },
                MulWideU32 {
                    dst_rd: off,
                    lhs_r: t_r,
                    rhs_u32: U32Operand::Imm { val: 2 },
                },
                LoadParamU64 {
                    dst_rd: o_base,
                    param_id: 2,
                },
                AddU64 {
                    dst_rd: o_base,
                    lhs_rd: o_base,
                    rhs_rd: off,
                },
                MovU32 {
                    dst_r: iv,
                    src_u32: U32Operand::Imm { val: 0 },
                },
                MovU32 {
                    dst_r: limit,
                    src_u32: U32Operand::Imm { val: trip_bound },
                },
                MovF32 {
                    dst_f: acc,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            ]
            .into_iter()
            .enumerate()
            .map(|(i, ins)| inst(i as u32, ins))
            .collect();
            body.push(KernelStmt::WhileLtU32 {
                site_id: 15,
                iv,
                limit,
                step: 1,
                cond_pred: Pred { id: 0 },
                loop_state_u32: vec![],
                loop_state_f32: vec![acc],
                body: vec![
                    inst(
                        16,
                        MulWideU32 {
                            dst_rd: off,
                            lhs_r: iv,
                            rhs_u32: U32Operand::Imm { val: byte_stride },
                        },
                    ),
                    inst(
                        17,
                        AddU64 {
                            dst_rd: ptr_a,
                            lhs_rd: a_base,
                            rhs_rd: off,
                        },
                    ),
                    inst(
                        18,
                        LdGlobalBf16ToF32 {
                            dst_f: fa,
                            tmp_h: ha,
                            addr_rd: ptr_a,
                        },
                    ),
                    inst(
                        19,
                        AddU64 {
                            dst_rd: ptr_b,
                            lhs_rd: b_base,
                            rhs_rd: off,
                        },
                    ),
                    inst(
                        20,
                        LdGlobalBf16ToF32 {
                            dst_f: fb,
                            tmp_h: hb,
                            addr_rd: ptr_b,
                        },
                    ),
                    inst(
                        21,
                        FmaRnF32 {
                            dst_f: acc,
                            a_f: fa,
                            b_f: fb,
                            c_f: acc,
                        },
                    ),
                ],
            });
            body.push(inst(
                22,
                StGlobalF32AsBf16 {
                    addr_rd: o_base,
                    tmp_h: ha,
                    val_f: acc,
                },
            ));
            KernelProgram {
                reg_p_count: 1,
                reg_h_count: 2,
                reg_r_count: 6,
                reg_rd_count: 6,
                reg_f_count: 3,
                body,
            }
        };
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&build_prog(k_len, 2)).unwrap();
        let param = |i, name: &[u8]| CoreParamDecl {
            param_id: i,
            name: name.to_vec(),
            kind: CoreParamKind::Ptr { buf_id: i },
        };
        for arch in [TargetArch::Sm90a, TargetArch::Sm120a] {
            let l = CoreLaunch {
                entry_name: b"bf16_dot_loop".to_vec(),
                target_arch: arch,
                block: [64, 1, 1],
                grid: [
                    DimExpr::Const { val: 1024 },
                    DimExpr::Const { val: 1 },
                    DimExpr::Const { val: 1 },
                ],
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                max_smem_limit: hw_profile(arch).caps.max_smem_bytes,
                maxnreg: None,
                params: vec![param(0, b"pa"), param(1, b"pb"), param(2, b"po")],
                tensor_maps: vec![],
                shared_regions: vec![],
            };
            let lb = freeze_launch(&l).unwrap();
            let plain = verify(&sb, &pb, &lb, None);
            let k_plain = match plain.verdict {
                Verdict::Pass(k) => k,
                Verdict::Fail(w) => panic!("expected Pass ({arch:?}), got Fail({w:?})"),
                Verdict::Invalid(e) => panic!("expected Pass ({arch:?}), got Invalid({e:?})"),
                Verdict::Inconclusive(p) => {
                    panic!("expected Pass ({arch:?}), got Inconclusive({p:?})")
                }
            };
            let scoped = [ScopedRepresents {
                statement: 15,
                scope: HintScope::TopLevel,
                result: RegF32 { id: 0 },
                value: vid(9),
                slice: TargetSlice::SymbolicCoord,
            }];
            let track_bindings = [TrackBinding::Register {
                reg: RegF32 { id: 0 },
                projection: Projection::Decoded,
            }];
            let track_nodes = [Expr::Scalar { id: 0 }];
            let tracks = [Track {
                loop_statement: 15,
                bindings: &track_bindings,
                nodes: &track_nodes,
                root: vid(0),
            }];
            let h = Hints {
                contract: &sb,
                program: &pb,
                launch: &lb,
                observations: &[],
                scoped: &scoped,
                reads_from: &[],
                tracks: &tracks,
            };
            let guided = verify(&sb, &pb, &lb, Some(&h));
            assert!(guided.work.issue.is_none());
            assert!(guided.work.reused >= 2);
            let Verdict::Pass(k_guided) = guided.verdict else {
                panic!("expected Pass with valid hints ({arch:?})");
            };
            assert_eq!(k_plain.emit(), k_guided.emit());

            // Adversarial hint erasure: wrong/stale, foreign, oversized, and contradictory
            // hints must never cause Invalid or alter the certified PTX bytes.
            let stale_scoped = [ScopedRepresents {
                statement: 999,
                scope: HintScope::TopLevel,
                result: RegF32 { id: 0 },
                value: vid(9),
                slice: TargetSlice::SymbolicCoord,
            }];
            let stale = Hints {
                scoped: &stale_scoped,
                ..h
            };
            let foreign = Hints {
                contract: &sb[..sb.len() - 1],
                ..h
            };
            let many_scoped = vec![scoped[0]; crate::advice::MAX_ROWS + 1];
            let oversized = Hints {
                scoped: &many_scoped,
                ..h
            };
            let conflicting_scoped = [
                scoped[0],
                ScopedRepresents {
                    value: vid(0),
                    ..scoped[0]
                },
            ];
            let contradictory = Hints {
                scoped: &conflicting_scoped,
                ..h
            };
            for bad_h in [stale, foreign, oversized, contradictory] {
                let rep = verify(&sb, &pb, &lb, Some(&bad_h));
                assert!(rep.work.issue.is_some());
                let Verdict::Pass(k_bad) = rep.verdict else {
                    panic!("expected Pass despite adversarial hints ({arch:?})");
                };
                assert_eq!(k_plain.emit(), k_bad.emit());
            }

            // Negative twins: truncated loop bound or wrong byte stride must never Pass
            // or spuriously Fail, with or without valid-looking hints.
            for bad in [build_prog(k_len - 1, 2), build_prog(k_len, 4)] {
                let pb_bad = freeze_program(&bad).unwrap();
                assert!(matches!(
                    verify(&sb, &pb_bad, &lb, None).verdict,
                    Verdict::Inconclusive(_)
                ));
                let h_twin = Hints {
                    program: &pb_bad,
                    ..h
                };
                let rep = verify(&sb, &pb_bad, &lb, Some(&h_twin));
                assert!(matches!(rep.verdict, Verdict::Inconclusive(_)));
            }
        }
    }

    #[test]
    fn symbolic_domain_distinguishes_valid_unsupported_from_malformed() {
        use crate::{verify, Verdict};
        use verikernel_model::launch::{CoreTensorMapDecl, SwizzleKind};
        use verimath_model::opspec::{DimBound, ScalarDecl};

        let assert_inconclusive = |s: &OpSpec, p: &KernelProgram, l: &CoreLaunch| {
            let sb = freeze_spec(s).unwrap();
            let pb = freeze_program(p).unwrap();
            let lb = freeze_launch(l).unwrap();
            assert!(matches!(
                verify(&sb, &pb, &lb, None).verdict,
                Verdict::Inconclusive(_)
            ));
        };
        let assert_invalid =
            |s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, expected: PrepareError| {
                let sb = freeze_spec(s).unwrap();
                let pb = freeze_program(p).unwrap();
                let lb = freeze_launch(l).unwrap();
                assert!(matches!(
                    verify(&sb, &pb, &lb, None).verdict,
                    Verdict::Invalid(e) if e == expected
                ));
            };
        let base_case = || -> (OpSpec, KernelProgram, CoreLaunch) {
            let s = OpSpec {
                domain: Domain {
                    dims: vec![DimBound {
                        min: 128,
                        max: 1024,
                        multiple_of: 128,
                    }],
                    scalars: vec![ScalarDecl {
                        dtype: Storage::U32,
                        binds_dim: Some(0),
                        positive: true,
                        value_range: None,
                    }],
                    constraints: vec![],
                    buffers: vec![
                        BufferDecl {
                            dtype: Storage::Bf16,
                            shape: vec![Extent::Dim { dim_id: 0 }],
                            value_range: None,
                            elem_invariant: None,
                        },
                        BufferDecl {
                            dtype: Storage::Bf16,
                            shape: vec![Extent::Dim { dim_id: 0 }],
                            value_range: None,
                            elem_invariant: None,
                        },
                    ],
                },
                math: Math {
                    nodes: vec![Expr::RealLit {
                        real_val: CoreDy { m: 0, e: 0 },
                    }],
                    outputs: vec![OutputDef {
                        target: 1,
                        body: ValueId { node: 0, output: 0 },
                    }],
                },
                numerics: Numerics {
                    mode: Mode::ExactAlgebraic,
                    min_acc_dtype: Storage::F32,
                    require_finite: true,
                    default_tolerance: Some(TolerancePolicy::Bounded {
                        abs_tol: CoreDy { m: 1, e: -4 },
                        rel_tol: CoreDy { m: 0, e: 0 },
                        scale: ToleranceScale::Exact,
                    }),
                    output_tolerance: vec![None, None],
                },
                effects: Effects {
                    access: vec![Access::In, Access::Out],
                    null_slot_protected: vec![false, false],
                },
            };
            let p = KernelProgram {
                reg_p_count: 1,
                reg_h_count: 1,
                reg_r_count: 2,
                reg_rd_count: 2,
                reg_f_count: 1,
                body: vec![
                    KernelStmt::Inst {
                        site_id: 0,
                        inst: LoadParamU64 {
                            dst_rd: Reg64 { id: 0 },
                            param_id: 0,
                        },
                    },
                    KernelStmt::Inst {
                        site_id: 1,
                        inst: LoadParamU32 {
                            dst_r: Reg32 { id: 0 },
                            param_id: 2,
                        },
                    },
                ],
            };
            let l = CoreLaunch {
                entry_name: b"sym_case".to_vec(),
                target_arch: TargetArch::Sm120a,
                block: [128, 1, 1],
                grid: [
                    DimExpr::CdivConst {
                        dim_id: 0,
                        divisor: 128,
                    },
                    DimExpr::Const { val: 1 },
                    DimExpr::Const { val: 1 },
                ],
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                max_smem_limit: 0,
                maxnreg: None,
                params: vec![
                    CoreParamDecl {
                        param_id: 0,
                        name: b"x".to_vec(),
                        kind: CoreParamKind::Ptr { buf_id: 0 },
                    },
                    CoreParamDecl {
                        param_id: 1,
                        name: b"y".to_vec(),
                        kind: CoreParamKind::Ptr { buf_id: 1 },
                    },
                    CoreParamDecl {
                        param_id: 2,
                        name: b"n".to_vec(),
                        kind: CoreParamKind::ScalarDim { dim_id: 0 },
                    },
                ],
                tensor_maps: vec![],
                shared_regions: vec![],
            };
            (s, p, l)
        };

        // 1. Valid 2D symbolic buffer -> Inconclusive (never Invalid).
        let (mut s, p, l) = base_case();
        s.domain.buffers[0].shape = vec![Extent::Dim { dim_id: 0 }, Extent::Const { val: 64 }];
        assert_inconclusive(&s, &p, &l);

        // 2. Valid 2D block + 2D symbolic grid within hardware limits -> Inconclusive.
        let (s, p, mut l) = base_case();
        l.block = [32, 4, 1];
        l.grid = [
            DimExpr::CdivConst {
                dim_id: 0,
                divisor: 32,
            },
            DimExpr::Const { val: 8 },
            DimExpr::Const { val: 1 },
        ];
        assert_inconclusive(&s, &p, &l);

        // 3. Valid empty-dims U32 scalar param (dsl/general ABI) -> Inconclusive.
        let (mut s, p, mut l) = base_case();
        s.domain.dims.clear();
        s.domain.scalars[0].binds_dim = None;
        s.domain.buffers[0].shape = vec![Extent::Const { val: 128 }];
        s.domain.buffers[1].shape = vec![Extent::Const { val: 128 }];
        l.grid[0] = DimExpr::Const { val: 1 };
        assert_inconclusive(&s, &p, &l);

        // 4. Valid F32 scalar declaration -> Inconclusive.
        let (mut s, p, l) = base_case();
        s.domain.scalars.push(ScalarDecl {
            dtype: Storage::F32,
            binds_dim: None,
            positive: false,
            value_range: None,
        });
        assert_inconclusive(&s, &p, &l);

        // 5. Valid u64 DimBound with max > u32::MAX -> Inconclusive.
        let (mut s, p, l) = base_case();
        s.domain.dims[0].max = u64::from(u32::MAX) + 128;
        assert_inconclusive(&s, &p, &l);

        // 6. Malformed dim bound ([5, 7] mod 4 unsatisfiable) -> Invalid.
        let (mut s, p, l) = base_case();
        s.domain.dims[0] = DimBound {
            min: 5,
            max: 7,
            multiple_of: 4,
        };
        assert_invalid(
            &s,
            &p,
            &l,
            PrepareError::SymbolicDomain(symbolic_domain::SymbolicDomainError::InvalidDimBound {
                dim_id: 0,
            }),
        );

        // 7. Malformed zero divisor in DimExpr -> Invalid.
        let (s, p, mut l) = base_case();
        l.grid[0] = DimExpr::CdivConst {
            dim_id: 0,
            divisor: 0,
        };
        assert_invalid(
            &s,
            &p,
            &l,
            PrepareError::SymbolicDomain(symbolic_domain::SymbolicDomainError::InvalidGridExpr {
                axis: 0,
            }),
        );

        // 8. Malformed LoadParamU32 targeting a Ptr parameter -> Invalid.
        let (s, mut p, l) = base_case();
        p.body[1] = KernelStmt::Inst {
            site_id: 1,
            inst: LoadParamU32 {
                dst_r: Reg32 { id: 0 },
                param_id: 0,
            },
        };
        assert_invalid(
            &s,
            &p,
            &l,
            PrepareError::SymbolicDomain(symbolic_domain::SymbolicDomainError::InvalidParamLoad {
                site_id: 1,
                param_id: 0,
            }),
        );

        // 9. TensorMap parameter area uses 64B-aligned 128B slots (256 maps > 32764) -> Invalid.
        let (s, p, mut l) = base_case();
        l.tensor_maps = (0..256u32)
            .map(|map_id| CoreTensorMapDecl {
                map_id,
                buf_id: 0,
                box_dims: vec![16],
                elem_strides: vec![1],
                swizzle: SwizzleKind::Linear,
                oob_zero: false,
            })
            .collect();
        for map_id in 0..256u32 {
            let pid = 3 + map_id;
            l.params.push(CoreParamDecl {
                param_id: pid,
                name: format!("tm_{map_id}").into_bytes(),
                kind: CoreParamKind::TensorMap { map_id },
            });
        }
        assert_invalid(
            &s,
            &p,
            &l,
            PrepareError::SymbolicDomain(symbolic_domain::SymbolicDomainError::ParameterAreaLimit),
        );
    }
}
