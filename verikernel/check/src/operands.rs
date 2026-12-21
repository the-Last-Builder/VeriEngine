//! Structural operand and target checks. An error indicates an invalid or unsupported operand,
//! not a counterexample to an operator specification.
use crate::profile::{target_supports_setmaxnreg, target_supports_wgmma};
use verikernel_format::emit::{find_shared_decl, wgmma_bf16_shape, MAX_STMT_DEPTH};
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, CoreTensorMapDecl};
use verikernel_model::machine::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::numerics::rounding::{inverse_log_rounds_to, inverse_sqrt_rounds_to};
use verimath_model::{analysis::*, number::*, opspec::value::*};
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum OperandIssue {
    InvalidParamBinding,
    InvalidRegisterIndex,
    UnprovedConstant,
    InvalidSharedDecl,
    InvalidTensorMap,
    ZeroLoopStep,
    ZeroArrivals,
    UnsupportedArchFeature,
    UnsupportedInstructionPattern,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct OperandError {
    pub site_id: u32,
    pub code: OperandIssue,
}

fn operand_error(site_id: u32, code: OperandIssue) -> OperandError {
    OperandError { site_id, code }
}

/// All declarations resolve to the first matching ID, even on unvalidated input.
pub open spec fn spec_lookup<T>(entries: Seq<T>, ids: Seq<u32>, id: u32) -> Option<T> {
    match ids.index_of_first(id) {
        Some(i) => Some(entries[i]),
        None => None,
    }
}

proof fn lemma_lookup<T>(entries: Seq<T>, ids: Seq<u32>, id: u32, i: int)
    requires
        entries.len() == ids.len(),
        0 <= i <= ids.len(),
        forall|j: int| 0 <= j < i ==> ids[j] != id,
        i < ids.len() ==> ids[i] == id,
    ensures
        spec_lookup(entries, ids, id) == if i < entries.len() {
            Some(entries[i])
        } else {
            None
        },
{
    ids.index_of_first_ensures(id);
    if let Some(k) = ids.index_of_first(id) {
        assert(k == i);
    }
}

pub open spec fn spec_find_tensor_map(s: &CoreLaunch, map_id: u32) -> Option<CoreTensorMapDecl> {
    spec_lookup(s.tensor_maps@, s.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id), map_id)
}

pub fn find_tensor_map(s: &CoreLaunch, map_id: u32) -> (res: Option<&CoreTensorMapDecl>)
    ensures
        spec_find_tensor_map(s, map_id) == match res {
            Some(v) => Some(*v),
            None => None,
        },
{
    let ghost ids = s.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id);
    let mut i = 0;
    while i < s.tensor_maps.len()
        invariant
            ids == s.tensor_maps@.map_values(|x: CoreTensorMapDecl| x.map_id),
            i <= s.tensor_maps@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != map_id,
        decreases s.tensor_maps@.len() - i,
    {
        if s.tensor_maps[i].map_id == map_id {
            proof {
                lemma_lookup(s.tensor_maps@, ids, map_id, i as int);
            }
            return Some(&s.tensor_maps[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.tensor_maps@, ids, map_id, i as int);
    }
    None
}

pub open spec fn spec_find_param_decl(s: &CoreLaunch, param_id: u32) -> Option<CoreParamDecl> {
    spec_lookup(s.params@, s.params@.map_values(|x: CoreParamDecl| x.param_id), param_id)
}

pub fn find_param_decl(s: &CoreLaunch, param_id: u32) -> (res: Option<&CoreParamDecl>)
    ensures
        spec_find_param_decl(s, param_id) == match res {
            Some(v) => Some(*v),
            None => None,
        },
{
    let ghost ids = s.params@.map_values(|x: CoreParamDecl| x.param_id);
    let mut i = 0;
    while i < s.params.len()
        invariant
            ids == s.params@.map_values(|x: CoreParamDecl| x.param_id),
            i <= s.params@.len(),
            forall|j: int| 0 <= j < i ==> ids[j] != param_id,
        decreases s.params@.len() - i,
    {
        if s.params[i].param_id == param_id {
            proof {
                lemma_lookup(s.params@, ids, param_id, i as int);
            }
            return Some(&s.params[i]);
        }
        i += 1;
    }
    proof {
        lemma_lookup(s.params@, ids, param_id, i as int);
    }
    None
}

fn valid_r_regs(p: &KernelProgram, regs: &[Reg32]) -> (ok: bool)
    ensures
        ok ==> spec_r_slice_ok(regs@, p),
{
    let mut i = 0;
    while i < regs.len()
        invariant
            i <= regs@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] regs@[j].id < p.reg_r_count,
        decreases regs@.len() - i,
    {
        if regs[i].id >= p.reg_r_count {
            return false;
        }
        i += 1;
    }
    true
}

fn valid_f_regs(p: &KernelProgram, regs: &[RegF32]) -> (ok: bool)
    ensures
        ok ==> spec_f_slice_ok(regs@, p),
{
    let mut i = 0;
    while i < regs.len()
        invariant
            i <= regs@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] regs@[j].id < p.reg_f_count,
        decreases regs@.len() - i,
    {
        if regs[i].id >= p.reg_f_count {
            return false;
        }
        i += 1;
    }
    true
}

fn valid_mbar_reg(p: &KernelProgram, operand: MbarTarget) -> (ok: bool)
    ensures
        ok ==> spec_mbar_regs_ok(operand, p),
{
    match operand {
        MbarTarget::AddrReg { addr } => addr.id < p.reg_r_count,
        MbarTarget::StaticRegion { .. } => true,
    }
}

// Prove the declared mathematical source from an exact, singleton dyadic
// input. The finite series order is a checker budget, not a source hint.
fn check_constant(value: Constant, bits: u32) -> (ok: bool)
    ensures
        ok ==> value.rounds_to(bits),
{
    let n = match value {
        Constant::InvSqrt { n } | Constant::InvLog { n } => n,
    };
    let d = verimath_check::numerics::core_dy_from_int(n as i64);
    let input = CoreValueRange { lo: d, hi: d };
    let ok = match value {
        Constant::InvSqrt { .. } => inverse_sqrt_rounds_to(input, bits),
        Constant::InvLog { .. } => inverse_log_rounds_to(input, bits, 9),
    };
    proof {
        if ok {
            assert(n as real / 1real == n as real) by (nonlinear_arith);
            assert(real_dy(d) == n as real);
            lemma_point(n as real);
            let x = Cut::point(n as real);
            assert(!x.above(real_dy(input.hi)) && !x.below(real_dy(input.lo)));
            assert(value.rounds_to(bits));
        }
    }
    ok
}

fn constants_valid(inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> constant_valid(*inst),
{
    match inst {
        KernelInst::MovF32 { src_f32: op, .. }
        | KernelInst::SelpF32 { a_f32: op, .. }
        | KernelInst::MulRnF32 { rhs_f32: op, .. }
        | KernelInst::AddRnF32 { rhs_f32: op, .. } => match op {
            F32Operand::Rounded { value, bits } => check_constant(*value, *bits),
            _ => true,
        },
        _ => true,
    }
}

fn valid_f32_operand(p: &KernelProgram, operand: F32Operand) -> (ok: bool)
    ensures
        ok ==> spec_f32_op_regs_ok(operand, p),
{
    match operand {
        F32Operand::Reg { reg } => reg.id < p.reg_f_count,
        F32Operand::Bits { .. } | F32Operand::Rounded { .. } => true,
    }
}

fn valid_u32_operand(p: &KernelProgram, operand: U32Operand) -> (ok: bool)
    ensures
        ok ==> spec_u32_op_regs_ok(operand, p),
{
    match operand {
        U32Operand::Reg { reg } => reg.id < p.reg_r_count,
        U32Operand::Imm { .. } => true,
    }
}

fn valid_parity_reg(p: &KernelProgram, operand: ParityOperand) -> (ok: bool)
    ensures
        ok ==> spec_parity_regs_ok(operand, p),
{
    match operand {
        ParityOperand::Reg { reg } => reg.id < p.reg_r_count,
        ParityOperand::Imm { .. } => true,
    }
}

fn valid_inst_regs(p: &KernelProgram, inst: &KernelInst, Ghost(l): Ghost<&CoreLaunch>) -> (ok: bool)
    requires
        constant_valid(*inst),
    ensures
        ok && spec_inst_contract_valid(l, inst) ==> spec_inst_regs_and_arch_ok(
            *inst,
            p,
            spec_hw_profile(l.target_arch),
        ),
{
    assert(spec_hw_profile(l.target_arch).caps.supports_setmaxnreg
        == l.target_arch.spec_supports_setmaxnreg());
    assert(spec_hw_profile(l.target_arch).caps.supports_wgmma
        == l.target_arch.spec_supports_wgmma());
    match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. } => dst_r.id < p.reg_r_count,
        KernelInst::LoadParamU64 { dst_rd, .. }
        | KernelInst::LoadParamTensorMap { dst_rd, .. } => dst_rd.id < p.reg_rd_count,
        KernelInst::MovU32 { dst_r, src_u32 } => dst_r.id < p.reg_r_count && valid_u32_operand(
            p,
            *src_u32,
        ),
        KernelInst::MovF32 { dst_f, src_f32 } => dst_f.id < p.reg_f_count && valid_f32_operand(
            p,
            *src_f32,
        ),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => dst_r.id < p.reg_r_count && lhs_r.id
            < p.reg_r_count && valid_u32_operand(p, *rhs_u32),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => dst_r.id < p.reg_r_count && a_r.id
            < p.reg_r_count && valid_u32_operand(p, *b_u32) && c_r.id < p.reg_r_count,
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => dst_r.id < p.reg_r_count && lhs_r.id
            < p.reg_r_count && rhs_r.id < p.reg_r_count,
        KernelInst::ShlB32 { dst_r, src_r, .. }
        | KernelInst::ShrU32 { dst_r, src_r, .. }
        | KernelInst::AndB32 { dst_r, src_r, .. } => dst_r.id < p.reg_r_count && src_r.id
            < p.reg_r_count,
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => dst_r.id < p.reg_r_count
            && valid_u32_operand(p, *a_u32) && valid_u32_operand(p, *b_u32) && pred.id
            < p.reg_p_count,
        KernelInst::CvtU64U32 { dst_rd, src_r } => dst_rd.id < p.reg_rd_count && src_r.id
            < p.reg_r_count,
        KernelInst::OrB64Imm { dst_rd, src_rd, .. } => dst_rd.id < p.reg_rd_count && src_rd.id
            < p.reg_rd_count,
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => dst_rd.id < p.reg_rd_count && lhs_rd.id
            < p.reg_rd_count && rhs_rd.id < p.reg_rd_count,
        KernelInst::AddU64Imm { dst_rd, lhs_rd, .. } => dst_rd.id < p.reg_rd_count && lhs_rd.id
            < p.reg_rd_count,
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => dst_rd.id < p.reg_rd_count && lhs_r.id
            < p.reg_r_count && valid_u32_operand(p, *rhs_u32),
        KernelInst::SetpU32 { dst_p, lhs_r, rhs_u32, .. } => dst_p.id < p.reg_p_count && lhs_r.id
            < p.reg_r_count && valid_u32_operand(p, *rhs_u32),
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => dst_f.id < p.reg_f_count && lhs_f.id
            < p.reg_f_count && valid_f32_operand(p, *rhs_f32),
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f }
        | KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => dst_f.id < p.reg_f_count && lhs_f.id
            < p.reg_f_count && rhs_f.id < p.reg_f_count,
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => dst_f.id < p.reg_f_count && a_f.id
            < p.reg_f_count && b_f.id < p.reg_f_count && c_f.id < p.reg_f_count,
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => dst_f.id < p.reg_f_count
            && valid_f32_operand(p, *a_f32) && b_f.id < p.reg_f_count && pred.id < p.reg_p_count,
        KernelInst::Ex2ApproxF32 { dst_f, src_f, .. }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f }
        | KernelInst::RsqrtApproxFtzF32 { dst_f, src_f }
        | KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } => dst_f.id < p.reg_f_count && src_f.id
            < p.reg_f_count,
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => dst_r.id < p.reg_r_count && hi_f.id
            < p.reg_f_count && lo_f.id < p.reg_f_count,
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => dst_f.id < p.reg_f_count && addr_rd.id
            < p.reg_rd_count,
        KernelInst::StGlobalF32 { addr_rd, val_f } => addr_rd.id < p.reg_rd_count && val_f.id
            < p.reg_f_count,
        KernelInst::LdGlobalU32 { dst_r, addr_rd }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => dst_r.id < p.reg_r_count
            && addr_rd.id < p.reg_rd_count,
        KernelInst::StGlobalU32 { addr_rd, val_r }
        | KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => addr_rd.id < p.reg_rd_count
            && val_r.id < p.reg_r_count,
        KernelInst::LdGlobalU64 { dst_rd, addr_rd } => dst_rd.id < p.reg_rd_count && addr_rd.id
            < p.reg_rd_count,
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => dst_f.id < p.reg_f_count
            && tmp_h.id < p.reg_h_count && addr_rd.id < p.reg_rd_count,
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => addr_rd.id < p.reg_rd_count
            && tmp_h.id < p.reg_h_count && val_f.id < p.reg_f_count,
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, .. } => valid_r_regs(p, dst_r4.as_slice())
            && addr_r.id < p.reg_r_count,
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, .. } => addr_r.id < p.reg_r_count
            && valid_r_regs(p, vals_r4.as_slice()),
        KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, mbar, .. } => desc_rd.id
            < p.reg_rd_count && dst_smem.id < p.reg_r_count && valid_r_regs(p, coords.as_slice())
            && valid_mbar_reg(p, *mbar),
        KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } => desc_rd.id < p.reg_rd_count
            && valid_r_regs(p, coords.as_slice()) && src_smem.id < p.reg_r_count,
        KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::BarSync
        | KernelInst::FenceMbarrierInitReleaseCluster
        | KernelInst::SetMaxNReg { .. }
        | KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => true,
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target } => valid_mbar_reg(p, *target),
        KernelInst::MbarrierWaitParity { target, parity, pred } => valid_mbar_reg(p, *target)
            && valid_parity_reg(p, *parity) && pred.id < p.reg_p_count,
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => valid_f_regs(
            p,
            d_f4.as_slice(),
        ) && valid_r_regs(p, a_r4.as_slice()) && valid_r_regs(p, b_r2.as_slice()) && valid_f_regs(
            p,
            c_f4.as_slice(),
        ),
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, desc_a, desc_b, .. } => valid_f_regs(
            p,
            d_regs.as_slice(),
        ) && desc_a.id < p.reg_rd_count && desc_b.id < p.reg_rd_count,
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, .. } => valid_f_regs(
            p,
            d_regs.as_slice(),
        ) && valid_r_regs(p, a_r4.as_slice()) && desc_b.id < p.reg_rd_count,
    }
}

pub open spec fn spec_mbar_declared(l: &CoreLaunch, target: MbarTarget) -> bool {
    match target {
        MbarTarget::StaticRegion { region_id } => verikernel_model::encoding::spec_find_shared_decl(
            l,
            region_id,
        ) is Some,
        MbarTarget::AddrReg { .. } => true,
    }
}

fn mbar_declared(l: &CoreLaunch, target: MbarTarget) -> (ok: bool)
    ensures
        ok ==> spec_mbar_declared(l, target),
{
    match target {
        MbarTarget::StaticRegion { region_id } => find_shared_decl(l, region_id).is_some(),
        MbarTarget::AddrReg { .. } => true,
    }
}

pub open spec fn spec_tma_rank_valid(l: &CoreLaunch, id: u32, rank: nat) -> bool {
    match spec_find_tensor_map(l, id) {
        Some(m) => {
            &&& 1 <= rank <= 5
            &&& m.box_dims@.len() == rank
            &&& m.elem_strides@.len() == rank
            &&& forall|d: int|
                0 <= d < rank ==> 1 <= #[trigger] m.box_dims@[d] <= 256 && 1 <= m.elem_strides@[d]
                    <= 8
        },
        None => false,
    }
}

fn valid_tma_rank(l: &CoreLaunch, id: u32, rank: usize) -> (ok: bool)
    ensures
        ok ==> spec_tma_rank_valid(l, id, rank as nat),
{
    let Some(m) = find_tensor_map(l, id) else {
        return false;
    };
    if rank == 0 || rank > 5 || m.box_dims.len() != rank || m.elem_strides.len() != rank {
        return false;
    }
    let mut d: usize = 0;
    while d < rank
        invariant
            d <= rank == m.box_dims@.len() == m.elem_strides@.len(),
            forall|k: int|
                0 <= k < d ==> 1 <= #[trigger] m.box_dims@[k] <= 256 && 1 <= m.elem_strides@[k]
                    <= 8,
        decreases rank - d,
    {
        if m.box_dims[d] == 0 || m.box_dims[d] > 256 || m.elem_strides[d] == 0 || m.elem_strides[d]
            > 8 {
            return false;
        }
        d += 1;
    }
    true
}

pub open spec fn spec_inst_contract_valid(l: &CoreLaunch, inst: &KernelInst) -> bool {
    match inst {
        KernelInst::LoadParamU32 { param_id, .. } => match spec_find_param_decl(l, *param_id) {
            Some(p) => p.kind is ScalarDim,
            None => false,
        },
        KernelInst::LoadParamU64 { param_id, .. } => match spec_find_param_decl(l, *param_id) {
            Some(p) => p.kind is Ptr,
            None => false,
        },
        KernelInst::LoadParamTensorMap { param_id, .. } => match spec_find_param_decl(
            l,
            *param_id,
        ) {
            Some(p) => match p.kind {
                CoreParamKind::TensorMap { map_id } => spec_find_tensor_map(l, map_id) is Some,
                _ => false,
            },
            None => false,
        },
        KernelInst::SmemBase { region_id, .. } => verikernel_model::encoding::spec_find_shared_decl(
            l,
            *region_id,
        ) is Some,
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => spec_tma_rank_valid(
            l,
            *map_id,
            coords@.len(),
        ) && spec_mbar_declared(l, *mbar),
        KernelInst::TmaStoreS2G { map_id, coords, .. } => spec_tma_rank_valid(
            l,
            *map_id,
            coords@.len(),
        ),
        KernelInst::MbarrierInit { target, expected_arrivals } => 0 < *expected_arrivals <= 1048575
            && spec_mbar_declared(l, *target),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => *tx_bytes <= 1048575
            && spec_mbar_declared(l, *target),
        KernelInst::MbarrierArrive { target } => spec_mbar_declared(l, *target),
        KernelInst::MbarrierWaitParity { target, parity, .. } => spec_mbar_declared(l, *target)
            && match *parity {
            ParityOperand::Imm { val } => val <= 1,
            ParityOperand::Reg { .. } => true,
        },
        KernelInst::BulkWaitGroup { max_pending, .. } => *max_pending <= WGMMA_MAX_PENDING,
        KernelInst::SetMaxNReg { regs, .. } => l.target_arch.spec_supports_setmaxnreg() && 24
            <= *regs <= 256 && *regs % 8 == 0,
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. }
        | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { .. } => {
            l.target_arch.spec_supports_wgmma() && wgmma_qualified(*inst)
        },
        _ => true,
    }
}

fn validate_inst(p: &KernelProgram, l: &CoreLaunch, inst: &KernelInst, site: u32) -> (res: Result<
    (),
    OperandError,
>)
    ensures
        res is Ok ==> spec_inst_regs_and_arch_ok(*inst, p, spec_hw_profile(l.target_arch))
            && spec_inst_contract_valid(l, inst),
{
    if !constants_valid(inst) {
        return Err(operand_error(site, OperandIssue::UnprovedConstant));
    }
    if !valid_inst_regs(p, inst, Ghost(l)) {
        return Err(operand_error(site, OperandIssue::InvalidRegisterIndex));
    }
    match inst {
        KernelInst::LoadParamU32 { param_id, .. } => match find_param_decl(l, *param_id) {
            Some(param) if matches!(param.kind, CoreParamKind::ScalarDim { .. }) => (),
            _ => return Err(operand_error(site, OperandIssue::InvalidParamBinding)),
        },
        KernelInst::LoadParamU64 { param_id, .. } => match find_param_decl(l, *param_id) {
            Some(param) if matches!(param.kind, CoreParamKind::Ptr { .. }) => (),
            _ => return Err(operand_error(site, OperandIssue::InvalidParamBinding)),
        },
        KernelInst::LoadParamTensorMap { param_id, .. } => {
            let param = match find_param_decl(l, *param_id) {
                Some(param) => param,
                None => return Err(operand_error(site, OperandIssue::InvalidParamBinding)),
            };
            match param.kind {
                CoreParamKind::TensorMap { map_id } => {
                    if find_tensor_map(l, map_id).is_none() {
                        return Err(operand_error(site, OperandIssue::InvalidTensorMap));
                    }
                },
                _ => return Err(operand_error(site, OperandIssue::InvalidParamBinding)),
            }
        },
        KernelInst::SmemBase { region_id, .. } => {
            if find_shared_decl(l, *region_id).is_none() {
                return Err(operand_error(site, OperandIssue::InvalidSharedDecl));
            }
        },
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => {
            if !valid_tma_rank(l, *map_id, coords.len()) {
                return Err(operand_error(site, OperandIssue::InvalidTensorMap));
            }
            if !mbar_declared(l, *mbar) {
                return Err(operand_error(site, OperandIssue::InvalidSharedDecl));
            }
        },
        KernelInst::TmaStoreS2G { map_id, coords, .. } => {
            if !valid_tma_rank(l, *map_id, coords.len()) {
                return Err(operand_error(site, OperandIssue::InvalidTensorMap));
            }
        },
        KernelInst::MbarrierInit { target, expected_arrivals } => {
            if *expected_arrivals == 0 {
                return Err(operand_error(site, OperandIssue::ZeroArrivals));
            }
            if *expected_arrivals > 1048575 {
                return Err(operand_error(site, OperandIssue::UnsupportedInstructionPattern));
            }
            if !mbar_declared(l, *target) {
                return Err(operand_error(site, OperandIssue::InvalidSharedDecl));
            }
        },
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => {
            if *tx_bytes > 1048575 {
                return Err(operand_error(site, OperandIssue::UnsupportedInstructionPattern));
            }
            if !mbar_declared(l, *target) {
                return Err(operand_error(site, OperandIssue::InvalidSharedDecl));
            }
        },
        KernelInst::MbarrierArrive { target } => {
            if !mbar_declared(l, *target) {
                return Err(operand_error(site, OperandIssue::InvalidSharedDecl));
            }
        },
        KernelInst::MbarrierWaitParity { target, parity, .. } => {
            if matches!(parity, ParityOperand::Imm { val } if *val > 1) {
                return Err(operand_error(site, OperandIssue::UnsupportedInstructionPattern));
            }
            if !mbar_declared(l, *target) {
                return Err(operand_error(site, OperandIssue::InvalidSharedDecl));
            }
        },
        KernelInst::BulkWaitGroup { max_pending, .. } => {
            if *max_pending > WGMMA_MAX_PENDING {
                return Err(operand_error(site, OperandIssue::UnsupportedInstructionPattern));
            }
        },
        KernelInst::SetMaxNReg { regs, .. } => {
            if !target_supports_setmaxnreg(l.target_arch) {
                return Err(operand_error(site, OperandIssue::UnsupportedArchFeature));
            }
            if !(24..=256).contains(regs) || *regs % 8 != 0 {
                return Err(operand_error(site, OperandIssue::InvalidRegisterIndex));
            }
        },
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => {
            if !target_supports_wgmma(l.target_arch) {
                return Err(operand_error(site, OperandIssue::UnsupportedArchFeature));
            }
            if matches!(inst, KernelInst::WgmmaWaitGroup { max_pending } if *max_pending > WGMMA_MAX_PENDING) {
                return Err(operand_error(site, OperandIssue::UnsupportedInstructionPattern));
            }
        },
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => {
            if !target_supports_wgmma(l.target_arch) {
                return Err(operand_error(site, OperandIssue::UnsupportedArchFeature));
            }
            if !wgmma_bf16_shape(*n_dim, d_regs.len()) {
                return Err(operand_error(site, OperandIssue::UnsupportedInstructionPattern));
            }
        },
        _ => (),
    }
    Ok(())
}

pub open spec fn spec_body_valid(p: &KernelProgram, l: &CoreLaunch, body: &Vec<KernelStmt>) -> bool
    decreases *body,
{
    forall|i: int| #![trigger body@[i]] 0 <= i < body@.len() ==> spec_stmt_valid(p, l, &body@[i])
}

pub open spec fn spec_stmt_valid(p: &KernelProgram, l: &CoreLaunch, stmt: &KernelStmt) -> bool
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => spec_inst_regs_and_arch_ok(
            *inst,
            p,
            spec_hw_profile(l.target_arch),
        ) && spec_inst_contract_valid(l, inst),
        KernelStmt::If { cond, then_body, else_body, .. } => cond.id < p.reg_p_count
            && spec_body_valid(p, l, then_body) && spec_body_valid(p, l, else_body),
        KernelStmt::WhileLtU32 {
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
            ..
        } => {
            &&& iv.id < p.reg_r_count && limit.id < p.reg_r_count && cond_pred.id < p.reg_p_count
            &&& *step > 0
            &&& spec_r_slice_ok(loop_state_u32@, p) && spec_f_slice_ok(loop_state_f32@, p)
            &&& spec_body_valid(p, l, body)
        },
    }
}

pub open spec fn spec_program_well_formed(p: &KernelProgram, l: &CoreLaunch) -> bool {
    spec_body_valid(p, l, &p.body)
}

// Structural validation visits a vector by index; the machine specification consumes its head.
proof fn lemma_body_regs(p: &KernelProgram, l: &CoreLaunch, body: Seq<KernelStmt>)
    requires
        forall|i: int| #![trigger body[i]] 0 <= i < body.len() ==> spec_stmt_valid(p, l, &body[i]),
    ensures
        spec_body_regs_and_arch_ok(body, p, spec_hw_profile(l.target_arch)),
    decreases body,
{
    if body.len() > 0 {
        assert(spec_stmt_valid(p, l, &body[0]));
        match body[0] {
            KernelStmt::Inst { .. } => {},
            KernelStmt::If { then_body, else_body, .. } => {
                lemma_body_regs(p, l, then_body@);
                lemma_body_regs(p, l, else_body@);
            },
            KernelStmt::WhileLtU32 { body: inner, .. } => lemma_body_regs(p, l, inner@),
        }
        let rest = body.skip(1);
        assert forall|i: int| #![trigger rest[i]] 0 <= i < rest.len() implies spec_stmt_valid(
            p,
            l,
            &rest[i],
        ) by {
            assert(rest[i] == body[i + 1]);
        }
        lemma_body_regs(p, l, rest);
    }
}

fn validate_body(p: &KernelProgram, l: &CoreLaunch, body: &Vec<KernelStmt>, depth: u32) -> (res:
    Result<(), OperandError>)
    ensures
        res is Ok ==> spec_body_valid(p, l, body),
    decreases *body,
{
    let mut i = 0;
    while i < body.len()
        invariant
            i <= body@.len(),
            forall|j: int| #![trigger body@[j]] 0 <= j < i ==> spec_stmt_valid(p, l, &body@[j]),
        decreases body@.len() - i,
    {
        if let Err(e) = validate_stmt(p, l, &body[i], depth) {
            return Err(e);
        }
        i += 1;
    }
    Ok(())
}

fn validate_stmt(p: &KernelProgram, l: &CoreLaunch, stmt: &KernelStmt, depth: u32) -> (res: Result<
    (),
    OperandError,
>)
    ensures
        res is Ok ==> spec_stmt_valid(p, l, stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { site_id, inst } => validate_inst(p, l, inst, *site_id),
        KernelStmt::If { site_id, cond, then_body, else_body } => {
            if depth == 0 {
                return Err(operand_error(*site_id, OperandIssue::UnsupportedInstructionPattern));
            }
            if cond.id >= p.reg_p_count {
                return Err(operand_error(*site_id, OperandIssue::InvalidRegisterIndex));
            }
            if let Err(e) = validate_body(p, l, then_body, depth - 1) {
                return Err(e);
            }
            validate_body(p, l, else_body, depth - 1)
        },
        KernelStmt::WhileLtU32 {
            site_id,
            iv,
            limit,
            step,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
        } => {
            if depth == 0 {
                return Err(operand_error(*site_id, OperandIssue::UnsupportedInstructionPattern));
            }
            if *step == 0 {
                return Err(operand_error(*site_id, OperandIssue::ZeroLoopStep));
            }
            if iv.id >= p.reg_r_count || limit.id >= p.reg_r_count || cond_pred.id >= p.reg_p_count
                || !valid_r_regs(p, loop_state_u32.as_slice()) || !valid_f_regs(
                p,
                loop_state_f32.as_slice(),
            ) {
                return Err(operand_error(*site_id, OperandIssue::InvalidRegisterIndex));
            }
            validate_body(p, l, body, depth - 1)
        },
    }
}

pub fn validate_program_regs_and_arch(prog: &KernelProgram, launch: &CoreLaunch) -> (res: Result<
    (),
    OperandError,
>)
    ensures
        res is Ok ==> spec_reg_counts_valid(prog) && spec_program_well_formed(prog, launch),
        res is Ok ==> spec_body_regs_and_arch_ok(
            prog.body@,
            prog,
            spec_hw_profile(launch.target_arch),
        ),
{
    if prog.reg_p_count > 4096 || prog.reg_h_count > 4096 || prog.reg_r_count > 4096
        || prog.reg_rd_count > 4096 || prog.reg_f_count > 4096 {
        return Err(operand_error(0, OperandIssue::InvalidRegisterIndex));
    }
    validate_body(prog, launch, &prog.body, MAX_STMT_DEPTH)?;
    proof {
        lemma_body_regs(prog, launch, prog.body@);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::{
        CmpOp, CoreSharedDecl, DimExpr, SharedElemKind, SwizzleKind, TargetArch,
    };
    fn param(param_id: u32, kind: CoreParamKind) -> CoreParamDecl {
        CoreParamDecl {
            param_id,
            name: format!("arg_{param_id}").into_bytes(),
            kind,
        }
    }

    fn tensor_map(map_id: u32, buf_id: u32) -> CoreTensorMapDecl {
        CoreTensorMapDecl {
            map_id,
            buf_id,
            box_dims: vec![16, 8],
            elem_strides: vec![1, 1],
            swizzle: SwizzleKind::Xor32B,
            oob_zero: true,
        }
    }

    fn shared(region_id: u32, align_bytes: u32, count: u32) -> CoreSharedDecl {
        CoreSharedDecl {
            region_id,
            name: format!("tile_{region_id}").into_bytes(),
            align_bytes,
            elem_bytes: 1,
            count,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        }
    }

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"_tile9".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [16, 2, 1],
            grid: [
                DimExpr::CdivConst {
                    dim_id: 1,
                    divisor: 16,
                },
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
            static_smem_bytes: 48,
            dynamic_smem_bytes: 16,
            max_smem_limit: 64,
            maxnreg: None,
            params: vec![
                param(1, CoreParamKind::Ptr { buf_id: 1 }),
                param(2, CoreParamKind::Ptr { buf_id: 2 }),
                param(3, CoreParamKind::Ptr { buf_id: 3 }),
                param(4, CoreParamKind::ScalarDim { dim_id: 1 }),
            ],
            tensor_maps: vec![],
            shared_regions: vec![
                shared(1, 1, 5),
                shared(2, 32, 16),
                CoreSharedDecl {
                    is_extern: true,
                    ..shared(3, 16, 0)
                },
            ],
        }
    }

    fn program(inst: KernelInst) -> KernelProgram {
        KernelProgram {
            reg_p_count: 1,
            reg_h_count: 1,
            reg_r_count: 4,
            reg_rd_count: 2,
            reg_f_count: 8,
            body: vec![KernelStmt::Inst { site_id: 17, inst }],
        }
    }

    fn check_inst(l: &CoreLaunch, inst: KernelInst) -> Result<(), OperandIssue> {
        validate_program_regs_and_arch(&program(inst), l).map_err(|e| {
            assert_eq!(e.site_id, 17);
            e.code
        })
    }

    #[test]
    fn rounded_constants_require_the_declared_source_even_in_an_untaken_arm() {
        let l = launch();
        let dst_f = RegF32 { id: 0 };
        let load = |value, bits| KernelInst::MovF32 {
            dst_f,
            src_f32: F32Operand::Rounded { value, bits },
        };
        let sqrt = Constant::InvSqrt { n: 128 };
        let log = Constant::InvLog { n: 2 };
        assert_eq!(check_inst(&l, load(sqrt, 0x3db5_04f3)), Ok(()));
        assert_eq!(check_inst(&l, load(log, 0x3fb8_aa3b)), Ok(()));
        assert_eq!(
            check_inst(&l, load(Constant::InvSqrt { n: 4 }, 0x3f00_0000)),
            Ok(())
        );
        let bad = OperandIssue::UnprovedConstant;
        for (src, bits) in [
            (sqrt, 0x3db5_04f2),
            (log, 0x3fb8_aa3c),
            (Constant::InvSqrt { n: 127 }, 0x3db5_04f3),
            (Constant::InvSqrt { n: 0 }, 0x7f80_0000),
            (Constant::InvLog { n: 1 }, 0x3fb8_aa3b),
            (log, 0x7fc0_0012),
        ] {
            assert_eq!(check_inst(&l, load(src, bits)), Err(bad));
        }
        let raw = KernelInst::MovF32 {
            dst_f,
            src_f32: F32Operand::Bits { bits: 0x7fc0_0012 },
        };
        assert_eq!(check_inst(&l, raw), Ok(()));
        let mut p = program(load(sqrt, 0x3db5_04f4));
        p.body = vec![KernelStmt::If {
            site_id: 3,
            cond: Pred { id: 0 },
            then_body: vec![],
            else_body: p.body,
        }];
        let error = validate_program_regs_and_arch(&p, &l).unwrap_err();
        assert_eq!((error.site_id, error.code), (17, bad));
    }

    #[test]
    fn wgmma_shapes_and_architecture_features() {
        let mut l = launch();
        let mma = |n_dim, count| KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: vec![RegF32 { id: 0 }; count].into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim,
            scale_d: true,
            trans_a: false,
            trans_b: true,
        };
        for inst in [
            KernelInst::WgmmaFence,
            KernelInst::WgmmaCommitGroup,
            KernelInst::WgmmaWaitGroup { max_pending: 0 },
            mma(8, 4),
        ] {
            assert_eq!(
                check_inst(&l, inst),
                Err(OperandIssue::UnsupportedArchFeature)
            );
        }
        l.target_arch = TargetArch::Sm90a;
        assert_eq!(check_inst(&l, mma(8, 4)), Ok(()));
        for n in (8..=256).step_by(8) {
            let regs = (0..n / 2)
                .rev()
                .map(|id| RegF32 { id })
                .collect::<Vec<_>>()
                .into();
            let mut p = program(KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs: regs,
                a_r4: std::array::from_fn(|id| Reg32 { id: id as u32 }),
                desc_b: Reg64 { id: 1 },
                n_dim: n,
                scale_d: false,
                trans_b: false,
            });
            p.reg_f_count = n / 2;
            assert_eq!(validate_program_regs_and_arch(&p, &l), Ok(()));
        }
        for (width, count) in [(0, 0), (264, 132), (24, 11), (24, 13)] {
            assert_eq!(
                check_inst(&l, mma(width, count)),
                Err(OperandIssue::UnsupportedInstructionPattern)
            );
        }
        for (count, expected) in [
            (0, Ok(())),
            (7, Ok(())),
            (8, Err(OperandIssue::UnsupportedInstructionPattern)),
            (u32::MAX, Err(OperandIssue::UnsupportedInstructionPattern)),
        ] {
            assert_eq!(
                check_inst(&l, KernelInst::WgmmaWaitGroup { max_pending: count }),
                expected
            );
        }
        assert_eq!(
            check_inst(&l, mma(12, 6)),
            Err(OperandIssue::UnsupportedInstructionPattern)
        );
        assert_eq!(
            check_inst(&l, mma(16, 4)),
            Err(OperandIssue::UnsupportedInstructionPattern)
        );
        l.target_arch = TargetArch::Sm120;
        assert_eq!(
            check_inst(
                &l,
                KernelInst::SetMaxNReg {
                    regs: 64,
                    is_inc: true
                }
            ),
            Err(OperandIssue::UnsupportedArchFeature)
        );
    }

    #[test]
    fn instruction_register_classes_and_declaration_limits() {
        let l = launch();
        let r = Reg32 { id: 0 };
        let f = RegF32 { id: 0 };
        for inst in [
            KernelInst::MovU32 {
                dst_r: r,
                src_u32: U32Operand::Reg {
                    reg: Reg32 { id: 4 },
                },
            },
            KernelInst::LdGlobalF32 {
                dst_f: f,
                addr_rd: Reg64 { id: 2 },
            },
            KernelInst::StGlobalF32AsBf16 {
                addr_rd: Reg64 { id: 1 },
                tmp_h: Reg16 { id: 1 },
                val_f: f,
            },
            KernelInst::SetpU32 {
                dst_p: Pred { id: 1 },
                op: CmpOp::Eq,
                lhs_r: r,
                rhs_u32: U32Operand::Imm { val: 0 },
            },
            KernelInst::MmaSyncBf16M16N8K16 {
                d_f4: [f; 4],
                a_r4: [r; 4],
                b_r2: [r; 2],
                c_f4: [f, f, f, RegF32 { id: 8 }],
            },
        ] {
            assert_eq!(
                check_inst(&l, inst),
                Err(OperandIssue::InvalidRegisterIndex)
            );
        }
        let mut p = program(KernelInst::BarSync);
        p.reg_f_count = 4097;
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().code,
            OperandIssue::InvalidRegisterIndex
        );
    }

    #[test]
    fn program_validation_bounds_branch_and_loop_nesting() {
        let l = launch();
        for loops in [false, true] {
            let mut p = program(KernelInst::BarSync);
            for site_id in 0..=MAX_STMT_DEPTH {
                let cond = Pred { id: 0 };
                p.body = vec![if loops {
                    KernelStmt::WhileLtU32 {
                        site_id,
                        iv: Reg32 { id: 0 },
                        limit: Reg32 { id: 1 },
                        step: 1,
                        cond_pred: cond,
                        loop_state_u32: vec![],
                        loop_state_f32: vec![],
                        body: p.body,
                    }
                } else {
                    KernelStmt::If {
                        site_id,
                        cond,
                        then_body: vec![],
                        else_body: p.body,
                    }
                }];
                if site_id + 1 == MAX_STMT_DEPTH {
                    assert_eq!(validate_program_regs_and_arch(&p, &l), Ok(()));
                }
            }
            assert_eq!(
                validate_program_regs_and_arch(&p, &l).unwrap_err().code,
                OperandIssue::UnsupportedInstructionPattern
            );
        }
    }

    #[test]
    fn nested_control_flow_checks_both_branches_and_loop_state() {
        let l = launch();
        let mut p = program(KernelInst::BarSync);
        let r = Reg32 { id: 0 };
        let pred = Pred { id: 0 };
        let body = |step, state, dst| {
            vec![KernelStmt::WhileLtU32 {
                site_id: 3,
                iv: r,
                limit: Reg32 { id: 1 },
                step,
                cond_pred: pred,
                loop_state_u32: vec![r],
                loop_state_f32: vec![RegF32 { id: state }],
                body: vec![KernelStmt::If {
                    site_id: 4,
                    cond: pred,
                    then_body: vec![],
                    else_body: vec![KernelStmt::Inst {
                        site_id: 5,
                        inst: KernelInst::MovU32 {
                            dst_r: Reg32 { id: dst },
                            src_u32: U32Operand::Imm { val: 0 },
                        },
                    }],
                }],
            }]
        };
        p.body = body(1, 7, 3);
        assert_eq!(validate_program_regs_and_arch(&p, &l), Ok(()));
        p.body = body(0, 7, 3);
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().code,
            OperandIssue::ZeroLoopStep
        );
        p.body = body(1, 8, 3);
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().site_id,
            3
        );
        p.body = body(1, 7, 4);
        assert_eq!(
            validate_program_regs_and_arch(&p, &l).unwrap_err().site_id,
            5
        );
    }

    #[test]
    fn tma_bindings_coordinates_and_barriers() {
        let mut l = launch();
        let load = |rank, region_id| KernelInst::TmaLoadG2S {
            map_id: 9,
            desc_rd: Reg64 { id: 0 },
            dst_smem: Reg32 { id: 1 },
            coords: vec![Reg32 { id: 0 }; rank].into(),
            mbar: MbarTarget::StaticRegion { region_id },
        };
        assert_eq!(
            check_inst(&l, load(2, 1)),
            Err(OperandIssue::InvalidTensorMap)
        );
        l.tensor_maps.push(tensor_map(9, 1));
        assert_eq!(check_inst(&l, load(2, 1)), Ok(()));
        assert_eq!(
            check_inst(&l, load(1, 1)),
            Err(OperandIssue::InvalidTensorMap)
        );
        assert_eq!(
            check_inst(&l, load(2, 9)),
            Err(OperandIssue::InvalidSharedDecl)
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::LoadParamU64 {
                    dst_rd: Reg64 { id: 0 },
                    param_id: 4
                }
            ),
            Err(OperandIssue::InvalidParamBinding)
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: 1 },
                    expected_arrivals: 0
                }
            ),
            Err(OperandIssue::ZeroArrivals)
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: 1 },
                    expected_arrivals: 1_048_575
                }
            ),
            Ok(())
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: 1 },
                    expected_arrivals: 1_048_576
                }
            ),
            Err(OperandIssue::UnsupportedInstructionPattern)
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::MbarrierArriveExpectTx {
                    target: MbarTarget::StaticRegion { region_id: 1 },
                    tx_bytes: 1_048_575
                }
            ),
            Ok(())
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::MbarrierArriveExpectTx {
                    target: MbarTarget::StaticRegion { region_id: 1 },
                    tx_bytes: 1_048_576
                }
            ),
            Err(OperandIssue::UnsupportedInstructionPattern)
        );
        for (val, expected) in [
            (0, Ok(())),
            (1, Ok(())),
            (2, Err(OperandIssue::UnsupportedInstructionPattern)),
        ] {
            assert_eq!(
                check_inst(
                    &l,
                    KernelInst::MbarrierWaitParity {
                        target: MbarTarget::StaticRegion { region_id: 1 },
                        parity: ParityOperand::Imm { val },
                        pred: Pred { id: 0 },
                    }
                ),
                expected
            );
        }
        assert_eq!(
            check_inst(
                &l,
                KernelInst::BulkWaitGroup {
                    max_pending: 7,
                    read_only: false
                }
            ),
            Ok(())
        );
        assert_eq!(
            check_inst(
                &l,
                KernelInst::BulkWaitGroup {
                    max_pending: 8,
                    read_only: true
                }
            ),
            Err(OperandIssue::UnsupportedInstructionPattern)
        );
        l.tensor_maps[0].box_dims = vec![257, 8];
        assert_eq!(
            check_inst(&l, load(2, 1)),
            Err(OperandIssue::InvalidTensorMap)
        );
        l.tensor_maps[0].box_dims = vec![0, 8];
        assert_eq!(
            check_inst(&l, load(2, 1)),
            Err(OperandIssue::InvalidTensorMap)
        );
        l.tensor_maps[0].box_dims = vec![16, 8];
        l.tensor_maps[0].elem_strides = vec![1, 9];
        assert_eq!(
            check_inst(&l, load(2, 1)),
            Err(OperandIssue::InvalidTensorMap)
        );
        l.tensor_maps[0].elem_strides = vec![0, 1];
        assert_eq!(
            check_inst(&l, load(2, 1)),
            Err(OperandIssue::InvalidTensorMap)
        );
    }
}
