//! Verified structured control-flow lowering and canonical PTX emission.
use self::Operand::*;
use crate::encoding_lemmas::*;
use std::sync::Arc;
use verikernel_model::encoding::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{
    CmpOp, CoreLaunch, CoreParamDecl, CoreParamKind, CoreSharedDecl, SharedElemKind, TargetArch,
};
use verikernel_model::machine;
use verikernel_model::machine::*;
use verikernel_model::theorems::*;
use vstd::prelude::*;

verus! {

/// Shared bound for structural lowering and operand traversal.
pub const MAX_STMT_DEPTH: u32 = 64;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EmitError {
    NestingLimit,
    LabelSpaceExhausted,
    InvalidEntryName,
    InvalidSymbolName,
    UnknownParamId,
    UnknownRegionId,
    UnknownTensorMapId,
    InvalidTmaRank,
    InvalidWgmmaShape,
}

// PTX identifiers use the ASCII subset shared by entry, parameter and region names.
pub open spec fn spec_name_byte(b: u8, first: bool) -> bool {
    b'A' <= b <= b'Z' || b'a' <= b <= b'z' || b == b'_' || (!first && (b'0' <= b <= b'9' || b
        == b'$'))
}

// PTX labels and data symbols share a namespace.
pub open spec fn spec_label_name(s: Seq<u8>) -> bool {
    &&& s.len() >= 3 && s[0] == b'L' && s[1] == b'_'
    &&& {
        ||| s.len() == 6 && s[2] == b'D' && s[3] == b'O' && s[4] == b'N' && s[5] == b'E'
        ||| forall|i: int| #![trigger s[i]] 2 <= i < s.len() ==> b'0' <= s[i] <= b'9'
    }
}

pub open spec fn spec_symbol(s: Seq<u8>) -> bool {
    &&& s.len() > 0 && !spec_label_name(s)
    &&& forall|i: int| 0 <= i < s.len() ==> spec_name_byte(s[i], i == 0)
}

/// Inclusive byte test shared by PTX and scalar symbol validation.
pub fn byte_in_range(b: u8, low: u8, high: u8) -> (ok: bool)
    ensures
        ok == (low <= b <= high),
{
    (low..=high).contains(&b)
}

fn label_name(s: &[u8]) -> (ok: bool)
    ensures
        ok == spec_label_name(s@),
{
    if s.len() < 3 || s[0] != b'L' || s[1] != b'_' {
        return false;
    }
    if s.len() == 6 && s[2] == b'D' && s[3] == b'O' && s[4] == b'N' && s[5] == b'E' {
        return true;
    }
    let mut i = 2;
    while i < s.len()
        invariant
            2 <= i <= s.len(),
            !(s.len() == 6 && s@[2] == b'D' && s@[3] == b'O' && s@[4] == b'N' && s@[5] == b'E'),
            forall|j: int| #![trigger s@[j]] 2 <= j < i ==> b'0' <= s@[j] <= b'9',
        decreases s.len() - i,
    {
        if !byte_in_range(s[i], b'0', b'9') {
            return false;
        }
        i += 1;
    }
    true
}

fn valid_symbol(s: &[u8]) -> (ok: bool)
    ensures
        ok == spec_symbol(s@),
{
    let mut i = 0;
    while i < s.len()
        invariant
            i <= s.len(),
            forall|j: int| 0 <= j < i ==> spec_name_byte(s@[j], j == 0),
        decreases s.len() - i,
    {
        let b = s[i];
        if !(byte_in_range(b, b'A', b'Z') || byte_in_range(b, b'a', b'z') || b == b'_' || (i != 0
            && (byte_in_range(b, b'0', b'9') || b == b'$'))) {
            assert(!spec_name_byte(s@[i as int], i == 0));
            return false;
        }
        i += 1;
    }
    !s.is_empty() && !label_name(s)
}

pub open spec fn spec_param_decl(l: CoreLaunch, param: CoreParamDecl) -> bool {
    spec_symbol(param.name@) && match param.kind {
        CoreParamKind::TensorMap { map_id } => spec_tma(l, map_id, None),
        _ => true,
    }
}

pub open spec fn spec_symbols_valid(l: CoreLaunch) -> bool {
    &&& spec_symbol(l.entry_name@)
    &&& forall|i: int| 0 <= i < l.params@.len() ==> spec_param_decl(l, l.params@[i])
    &&& forall|i: int| 0 <= i < l.shared_regions@.len() ==> spec_symbol(l.shared_regions@[i].name@)
}

fn check_symbols(l: &CoreLaunch) -> (res: Result<(), EmitError>)
    ensures
        res.is_ok() == spec_symbols_valid(*l),
{
    if !valid_symbol(&l.entry_name) {
        return Err(EmitError::InvalidEntryName);
    }
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params.len(),
            forall|j: int| 0 <= j < i ==> spec_param_decl(*l, l.params@[j]),
        decreases l.params.len() - i,
    {
        if !valid_symbol(&l.params[i].name) {
            return Err(EmitError::InvalidSymbolName);
        }
        if let CoreParamKind::TensorMap { map_id } = l.params[i].kind {
            check_tma(l, map_id, None)?;
        }
        i += 1;
    }
    let mut k = 0;
    while k < l.shared_regions.len()
        invariant
            k <= l.shared_regions.len(),
            forall|j: int| 0 <= j < k ==> spec_symbol(l.shared_regions@[j].name@),
        decreases l.shared_regions.len() - k,
    {
        if !valid_symbol(&l.shared_regions[k].name) {
            return Err(EmitError::InvalidSymbolName);
        }
        k += 1;
    }
    Ok(())
}

pub open spec fn spec_param(l: CoreLaunch, id: u32) -> bool {
    exists|i: int| 0 <= i < l.params@.len() && l.params@[i].param_id == id
}

fn param_name(l: &CoreLaunch, id: u32) -> (res: Option<&Vec<u8>>)
    ensures
        res.is_some() == spec_param(*l, id),
        res == match spec_find_param_decl(l, id) {
            Some(d) => Some(&d.name),
            None => None,
        },
{
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] l.params@[j]).param_id != id,
            spec_find_param_decl(l, id) == spec_find_param_rec(l.params@, id, i as int),
        decreases l.params.len() - i,
    {
        let d = &l.params[i];
        if d.param_id == id {
            return Some(&d.name);
        }
        i += 1;
    }
    None
}

/// Resolve the first matching declaration, even before symbol uniqueness has been established.
pub fn find_shared_decl(l: &CoreLaunch, id: u32) -> (res: Option<&CoreSharedDecl>)
    ensures
        spec_find_shared_decl(l, id) == match res {
            Some(d) => Some(*d),
            None => None,
        },
        res is Some ==> res->Some_0.region_id == id && (exists|i: int|
            0 <= i < l.shared_regions@.len() && #[trigger] l.shared_regions@[i] == *res->Some_0),
{
    let mut i = 0;
    while i < l.shared_regions.len()
        invariant
            i <= l.shared_regions.len(),
            spec_find_shared_decl(l, id) == spec_find_shared_rec(l.shared_regions@, id, i as int),
        decreases l.shared_regions.len() - i,
    {
        let d = &l.shared_regions[i];
        if d.region_id == id {
            return Some(d);
        }
        i += 1;
    }
    None
}

pub open spec fn spec_mbar(l: CoreLaunch, m: MbarTarget) -> bool {
    match m {
        MbarTarget::AddrReg { .. } => true,
        MbarTarget::StaticRegion { region_id } => spec_find_shared_decl(&l, region_id) is Some,
    }
}

fn known_mbar(l: &CoreLaunch, m: MbarTarget) -> (ok: bool)
    ensures
        ok == spec_mbar(*l, m),
{
    match m {
        MbarTarget::AddrReg { .. } => true,
        MbarTarget::StaticRegion { region_id } => find_shared_decl(l, region_id).is_some(),
    }
}

pub open spec fn spec_rank(dims: nat, coords: Option<usize>) -> bool {
    1 <= dims <= 5 && (coords.is_some() ==> coords->Some_0 == dims)
}

pub open spec fn spec_tma(l: CoreLaunch, id: u32, coords: Option<usize>) -> bool {
    exists|i: int|
        0 <= i < l.tensor_maps@.len() && l.tensor_maps@[i].map_id == id && spec_rank(
            l.tensor_maps@[i].box_dims@.len(),
            coords,
        )
}

fn check_tma(l: &CoreLaunch, id: u32, coords: Option<usize>) -> (res: Result<(), EmitError>)
    ensures
        res.is_ok() == spec_tma(*l, id, coords),
{
    let mut i = 0;
    let mut found = false;
    while i < l.tensor_maps.len()
        invariant
            i <= l.tensor_maps.len(),
            forall|j: int|
                0 <= j < i && l.tensor_maps@[j].map_id == id ==> !spec_rank(
                    l.tensor_maps@[j].box_dims@.len(),
                    coords,
                ),
        decreases l.tensor_maps.len() - i,
    {
        let map = &l.tensor_maps[i];
        if map.map_id == id {
            found = true;
            let dims = map.box_dims.len();
            let matches_rank = match coords {
                Some(n) => n == dims,
                None => true,
            };
            if (1..=5).contains(&dims) && matches_rank {
                return Ok(());
            }
        }
        i += 1;
    }
    Err(
        if found {
            EmitError::InvalidTmaRank
        } else {
            EmitError::UnknownTensorMapId
        },
    )
}

/// Check the common operand arity of the shared and register A forms.
pub fn wgmma_bf16_shape(n: u32, slots: usize) -> (ok: bool)
    ensures
        ok == spec_wgmma_bf16_shape(n, slots as nat),
{
    (8..=256).contains(&n) && n % 8 == 0 && slots == (n / 2) as usize
}

pub open spec fn spec_inst_emittable(l: CoreLaunch, inst: KernelInst) -> bool {
    match inst {
        KernelInst::LoadParamU32 { param_id, .. }
        | KernelInst::LoadParamU64 { param_id, .. }
        | KernelInst::LoadParamTensorMap { param_id, .. } => spec_param(l, param_id),
        KernelInst::SmemBase { region_id, .. } => spec_find_shared_decl(&l, region_id) is Some,
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArrive { target }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierWaitParity { target, .. } => spec_mbar(l, target),
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => spec_tma(
            l,
            map_id,
            Some(coords.len()),
        ) && spec_mbar(l, mbar),
        KernelInst::TmaStoreS2G { map_id, coords, .. } => spec_tma(l, map_id, Some(coords.len())),
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => spec_wgmma_bf16_shape(
            n_dim,
            d_regs@.len(),
        ),
        _ => true,
    }
}

fn check_inst(l: &CoreLaunch, inst: &KernelInst) -> (res: Result<(), EmitError>)
    ensures
        res.is_ok() == spec_inst_emittable(*l, *inst),
{
    match inst {
        KernelInst::LoadParamU32 { param_id, .. }
        | KernelInst::LoadParamU64 { param_id, .. }
        | KernelInst::LoadParamTensorMap { param_id, .. } => {
            if param_name(l, *param_id).is_none() {
                return Err(EmitError::UnknownParamId);
            }
        },
        KernelInst::SmemBase { region_id, .. } => {
            if find_shared_decl(l, *region_id).is_none() {
                return Err(EmitError::UnknownRegionId);
            }
        },
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArrive { target }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierWaitParity { target, .. } => {
            if !known_mbar(l, *target) {
                return Err(EmitError::UnknownRegionId);
            }
        },
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => {
            if !known_mbar(l, *mbar) {
                return Err(EmitError::UnknownRegionId);
            }
            return check_tma(l, *map_id, Some(coords.len()));
        },
        KernelInst::TmaStoreS2G { map_id, coords, .. } => return check_tma(
            l,
            *map_id,
            Some(coords.len()),
        ),
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => {
            return if wgmma_bf16_shape(*n_dim, d_regs.len()) {
                Ok(())
            } else {
                Err(EmitError::InvalidWgmmaShape)
            };
        },
        _ => {},
    }
    Ok(())
}

fn copy_inst(inst: &KernelInst) -> (out: KernelInst)
    ensures
        out == *inst,
{
    match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => KernelInst::LoadParamU32 {
            dst_r: *dst_r,
            param_id: *param_id,
        },
        KernelInst::LoadParamU64 { dst_rd, param_id } => KernelInst::LoadParamU64 {
            dst_rd: *dst_rd,
            param_id: *param_id,
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => KernelInst::LoadParamTensorMap {
            dst_rd: *dst_rd,
            param_id: *param_id,
        },
        KernelInst::ReadSpecial { dst_r, reg } => KernelInst::ReadSpecial {
            dst_r: *dst_r,
            reg: *reg,
        },
        KernelInst::MovU32 { dst_r, src_u32 } => KernelInst::MovU32 {
            dst_r: *dst_r,
            src_u32: *src_u32,
        },
        KernelInst::MovF32 { dst_f, src_f32 } => KernelInst::MovF32 {
            dst_f: *dst_f,
            src_f32: *src_f32,
        },
        KernelInst::SmemBase { dst_r, region_id } => KernelInst::SmemBase {
            dst_r: *dst_r,
            region_id: *region_id,
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => KernelInst::AddU32 {
            dst_r: *dst_r,
            lhs_r: *lhs_r,
            rhs_u32: *rhs_u32,
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => KernelInst::SubU32 {
            dst_r: *dst_r,
            lhs_r: *lhs_r,
            rhs_u32: *rhs_u32,
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => KernelInst::MulLoU32 {
            dst_r: *dst_r,
            lhs_r: *lhs_r,
            rhs_u32: *rhs_u32,
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => KernelInst::MadLoU32 {
            dst_r: *dst_r,
            a_r: *a_r,
            b_u32: *b_u32,
            c_r: *c_r,
        },
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => KernelInst::MinU32 {
            dst_r: *dst_r,
            lhs_r: *lhs_r,
            rhs_r: *rhs_r,
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => KernelInst::ShlB32 {
            dst_r: *dst_r,
            src_r: *src_r,
            shift: *shift,
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => KernelInst::ShrU32 {
            dst_r: *dst_r,
            src_r: *src_r,
            shift: *shift,
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => KernelInst::AndB32 {
            dst_r: *dst_r,
            src_r: *src_r,
            mask: *mask,
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => KernelInst::XorB32 {
            dst_r: *dst_r,
            lhs_r: *lhs_r,
            rhs_u32: *rhs_u32,
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => KernelInst::SelpU32 {
            dst_r: *dst_r,
            a_u32: *a_u32,
            b_u32: *b_u32,
            pred: *pred,
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => KernelInst::CvtU64U32 {
            dst_rd: *dst_rd,
            src_r: *src_r,
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => KernelInst::OrB64Imm {
            dst_rd: *dst_rd,
            src_rd: *src_rd,
            imm64: *imm64,
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => KernelInst::AddU64 {
            dst_rd: *dst_rd,
            lhs_rd: *lhs_rd,
            rhs_rd: *rhs_rd,
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => KernelInst::AddU64Imm {
            dst_rd: *dst_rd,
            lhs_rd: *lhs_rd,
            imm64: *imm64,
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => KernelInst::MulWideU32 {
            dst_rd: *dst_rd,
            lhs_r: *lhs_r,
            rhs_u32: *rhs_u32,
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => KernelInst::SetpU32 {
            dst_p: *dst_p,
            op: *op,
            lhs_r: *lhs_r,
            rhs_u32: *rhs_u32,
        },
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => KernelInst::AddRnF32 {
            dst_f: *dst_f,
            lhs_f: *lhs_f,
            rhs_f32: *rhs_f32,
        },
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => KernelInst::SubRnF32 {
            dst_f: *dst_f,
            lhs_f: *lhs_f,
            rhs_f: *rhs_f,
        },
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => KernelInst::MulRnF32 {
            dst_f: *dst_f,
            lhs_f: *lhs_f,
            rhs_f32: *rhs_f32,
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => KernelInst::FmaRnF32 {
            dst_f: *dst_f,
            a_f: *a_f,
            b_f: *b_f,
            c_f: *c_f,
        },
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => KernelInst::MaxF32 {
            dst_f: *dst_f,
            lhs_f: *lhs_f,
            rhs_f: *rhs_f,
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => KernelInst::SelpF32 {
            dst_f: *dst_f,
            a_f32: *a_f32,
            b_f: *b_f,
            pred: *pred,
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz } => KernelInst::Ex2ApproxF32 {
            dst_f: *dst_f,
            src_f: *src_f,
            ftz: *ftz,
        },
        KernelInst::RcpApproxFtzF32 { dst_f, src_f } => KernelInst::RcpApproxFtzF32 {
            dst_f: *dst_f,
            src_f: *src_f,
        },
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => KernelInst::CvtRnBf16x2F32 {
            dst_r: *dst_r,
            hi_f: *hi_f,
            lo_f: *lo_f,
        },
        KernelInst::ShflSyncBflyF32 {
            dst_f,
            src_f,
            offset,
            clamp,
            membermask,
        } => KernelInst::ShflSyncBflyF32 {
            dst_f: *dst_f,
            src_f: *src_f,
            offset: *offset,
            clamp: *clamp,
            membermask: *membermask,
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => KernelInst::LdGlobalF32 {
            dst_f: *dst_f,
            addr_rd: *addr_rd,
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => KernelInst::StGlobalF32 {
            addr_rd: *addr_rd,
            val_f: *val_f,
        },
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => KernelInst::LdGlobalBf16ToF32 {
            dst_f: *dst_f,
            tmp_h: *tmp_h,
            addr_rd: *addr_rd,
        },
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => KernelInst::StGlobalF32AsBf16 {
            addr_rd: *addr_rd,
            tmp_h: *tmp_h,
            val_f: *val_f,
        },
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => KernelInst::LdMatrixX4B16 {
            dst_r4: *dst_r4,
            addr_r: *addr_r,
            trans: *trans,
        },
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => KernelInst::StMatrixX4B16 {
            addr_r: *addr_r,
            vals_r4: *vals_r4,
            trans: *trans,
        },
        KernelInst::TmaLoadG2S {
            map_id,
            desc_rd,
            dst_smem,
            coords,
            mbar,
        } => KernelInst::TmaLoadG2S {
            map_id: *map_id,
            desc_rd: *desc_rd,
            dst_smem: *dst_smem,
            coords: coords.clone(),
            mbar: *mbar,
        },
        KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => KernelInst::TmaStoreS2G {
            map_id: *map_id,
            desc_rd: *desc_rd,
            coords: coords.clone(),
            src_smem: *src_smem,
        },
        KernelInst::BulkCommitGroup => KernelInst::BulkCommitGroup,
        KernelInst::BulkWaitGroup { max_pending, read_only } => KernelInst::BulkWaitGroup {
            max_pending: *max_pending,
            read_only: *read_only,
        },
        KernelInst::FenceProxyAsyncSharedCta => KernelInst::FenceProxyAsyncSharedCta,
        KernelInst::BarSync => KernelInst::BarSync,
        KernelInst::MbarrierInit { target, expected_arrivals } => KernelInst::MbarrierInit {
            target: *target,
            expected_arrivals: *expected_arrivals,
        },
        KernelInst::FenceMbarrierInitReleaseCluster => KernelInst::FenceMbarrierInitReleaseCluster,
        KernelInst::MbarrierArriveExpectTx {
            target,
            tx_bytes,
        } => KernelInst::MbarrierArriveExpectTx { target: *target, tx_bytes: *tx_bytes },
        KernelInst::MbarrierArrive { target } => KernelInst::MbarrierArrive { target: *target },
        KernelInst::MbarrierWaitParity { target, parity, pred } => KernelInst::MbarrierWaitParity {
            target: *target,
            parity: *parity,
            pred: *pred,
        },
        KernelInst::SetMaxNReg { regs, is_inc } => KernelInst::SetMaxNReg {
            regs: *regs,
            is_inc: *is_inc,
        },
        KernelInst::MmaSyncBf16M16N8K16 {
            d_f4,
            a_r4,
            b_r2,
            c_f4,
        } => KernelInst::MmaSyncBf16M16N8K16 { d_f4: *d_f4, a_r4: *a_r4, b_r2: *b_r2, c_f4: *c_f4 },
        KernelInst::WgmmaFence => KernelInst::WgmmaFence,
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: d_regs.clone(),
            desc_a: *desc_a,
            desc_b: *desc_b,
            n_dim: *n_dim,
            scale_d: *scale_d,
            trans_a: *trans_a,
            trans_b: *trans_b,
        },
        KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs,
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        } => KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs: d_regs.clone(),
            a_r4: *a_r4,
            desc_b: *desc_b,
            n_dim: *n_dim,
            scale_d: *scale_d,
            trans_b: *trans_b,
        },
        KernelInst::WgmmaCommitGroup => KernelInst::WgmmaCommitGroup,
        KernelInst::WgmmaWaitGroup { max_pending } => KernelInst::WgmmaWaitGroup {
            max_pending: *max_pending,
        },
        KernelInst::RsqrtApproxFtzF32 { dst_f, src_f } => KernelInst::RsqrtApproxFtzF32 {
            dst_f: *dst_f,
            src_f: *src_f,
        },
        KernelInst::LdGlobalU32 { dst_r, addr_rd } => KernelInst::LdGlobalU32 {
            dst_r: *dst_r,
            addr_rd: *addr_rd,
        },
        KernelInst::StGlobalU32 { addr_rd, val_r } => KernelInst::StGlobalU32 {
            addr_rd: *addr_rd,
            val_r: *val_r,
        },
        KernelInst::LdGlobalU64 { dst_rd, addr_rd } => KernelInst::LdGlobalU64 {
            dst_rd: *dst_rd,
            addr_rd: *addr_rd,
        },
        KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => KernelInst::LdAcquireSysGlobalU32 {
            dst_r: *dst_r,
            addr_rd: *addr_rd,
        },
        KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => KernelInst::StReleaseSysGlobalU32 {
            addr_rd: *addr_rd,
            val_r: *val_r,
        },
    }
}

// Count all labels owned by this statement, including its nested control flow.
pub open spec fn spec_stmt_need(stmt: KernelStmt) -> nat {
    machine::spec_label_need(seq![stmt])
}

pub proof fn lemma_label_step(body: Seq<KernelStmt>)
    requires
        body.len() > 0,
    ensures
        machine::spec_label_need(body) == spec_stmt_need(body[0]) + machine::spec_label_need(
            body.skip(1),
        ),
{
    assert(seq![body[0]].skip(1) =~= Seq::empty());
    reveal_with_fuel(machine::spec_label_need, 2);
}

pub open spec fn spec_body_valid(l: CoreLaunch, body: Vec<KernelStmt>, n: nat, depth: u32) -> bool
    decreases body, n,
{
    n == 0 || (n <= body@.len() && spec_body_valid(l, body, (n - 1) as nat, depth)
        && spec_stmt_valid(l, body@[n - 1], depth))
}

pub open spec fn spec_stmt_valid(l: CoreLaunch, stmt: KernelStmt, depth: u32) -> bool
    decreases stmt, 0nat,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => spec_inst_emittable(l, inst),
        KernelStmt::If { then_body, else_body, .. } => depth > 0 && spec_body_valid(
            l,
            then_body,
            then_body@.len(),
            (depth - 1) as u32,
        ) && spec_body_valid(l, else_body, else_body@.len(), (depth - 1) as u32),
        KernelStmt::WhileLtU32 { body, .. } => depth > 0 && spec_body_valid(
            l,
            body,
            body@.len(),
            (depth - 1) as u32,
        ),
    }
}

/// The launch and program, rather than the mathematical operator, determine encodability.
pub open spec fn spec_program_emittable(launch: CoreLaunch, prog: KernelProgram) -> bool {
    &&& spec_symbols_valid(launch)
    &&& machine::spec_label_need(prog.body@) < u32::MAX
    &&& spec_body_valid(launch, prog.body, prog.body@.len(), MAX_STMT_DEPTH)
}

broadcast proof fn append_lines(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>, c: Seq<FlatPtxLine>)
    ensures
        #[trigger] (a + (b + c)) == a + b + c,
{
    vstd::seq_lib::lemma_concat_associative(a, b, c);
}

broadcast proof fn append_line(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>, line: FlatPtxLine)
    ensures
        #[trigger] (a + b.push(line)) == (a + b).push(line),
{
    assert(a + b.push(line) =~= (a + b).push(line));
}

proof fn lemma_lower_step(body: Seq<KernelStmt>, start: nat)
    requires
        body.len() > 0,
    ensures
        machine::spec_lower_body(body, start) == machine::spec_lower_body(seq![body[0]], start)
            + machine::spec_lower_body(body.skip(1), start + spec_stmt_need(body[0])),
{
    broadcast use Seq::add_empty_right;

    assert(seq![body[0]].skip(1) =~= Seq::empty());
    reveal_with_fuel(machine::spec_label_need, 2);
    reveal_with_fuel(machine::spec_lower_body, 2);
}

fn lower_body(
    l: &CoreLaunch,
    body: &Vec<KernelStmt>,
    start: u32,
    depth: u32,
    out: &mut Vec<FlatPtxLine>,
) -> (res: Result<u32, EmitError>)
    ensures
        res.is_ok() == (spec_body_valid(*l, *body, body@.len(), depth) && start
            + machine::spec_label_need(body@) <= u32::MAX),
        res.is_ok() ==> res->Ok_0 == start + machine::spec_label_need(body@),
        res.is_ok() ==> final(out)@ == old(out)@ + machine::spec_lower_body(body@, start as nat),
    decreases *body,
{
    broadcast use Seq::add_empty_right;

    let mut i = 0;
    let mut res = Ok(start);
    assert(body@.skip(0) =~= body@);
    while i < body.len()
        invariant
            i <= body.len(),
            res.is_err() ==> !spec_body_valid(*l, *body, i as nat, depth) || start
                + machine::spec_label_need(body@) > u32::MAX,
            res.is_ok() ==> spec_body_valid(*l, *body, i as nat, depth),
            res.is_ok() ==> res->Ok_0 + machine::spec_label_need(body@.skip(i as int)) == start
                + machine::spec_label_need(body@),
            res.is_ok() ==> out@ + machine::spec_lower_body(body@.skip(i as int), res->Ok_0 as nat)
                == old(out)@ + machine::spec_lower_body(body@, start as nat),
        decreases body.len() - i,
    {
        if let Ok(next) = res {
            let ghost before = out@;
            let ghost rest = body@.skip(i as int);
            proof {
                assert(rest.skip(1) =~= body@.skip(i + 1));
                lemma_label_step(rest);
                lemma_lower_step(rest, next as nat);
            }
            res = lower_stmt(l, &body[i], next, depth, out);
            proof {
                if res.is_ok() {
                    let first = machine::spec_lower_body(seq![rest[0]], next as nat);
                    let tail = machine::spec_lower_body(rest.skip(1), res->Ok_0 as nat);
                    vstd::seq_lib::lemma_concat_associative(before, first, tail);
                }
            }
        }
        i += 1;
    }
    res
}

fn lower_stmt(
    l: &CoreLaunch,
    stmt: &KernelStmt,
    start: u32,
    depth: u32,
    out: &mut Vec<FlatPtxLine>,
) -> (res: Result<u32, EmitError>)
    ensures
        res.is_ok() == (spec_stmt_valid(*l, *stmt, depth) && start + spec_stmt_need(*stmt)
            <= u32::MAX),
        res.is_ok() ==> res->Ok_0 == start + spec_stmt_need(*stmt),
        res.is_ok() ==> final(out)@ == old(out)@ + machine::spec_lower_body(
            seq![*stmt],
            start as nat,
        ),
    decreases *stmt,
{
    broadcast use {append_lines, append_line, Seq::add_empty_right};

    assert(seq![*stmt].skip(1) =~= Seq::empty());
    assert(machine::spec_label_need(Seq::empty()) == 0);
    assert(machine::spec_lower_body(seq![*stmt].skip(1), start as nat + spec_stmt_need(*stmt))
        == Seq::empty());
    let ghost target = machine::spec_lower_body(seq![*stmt], start as nat);
    let ghost expected = old(out)@ + target;
    match stmt {
        KernelStmt::Inst { inst, .. } => {
            check_inst(l, inst)?;
            match inst {
                KernelInst::MbarrierWaitParity { pred, .. } => {
                    if start == u32::MAX {
                        return Err(EmitError::LabelSpaceExhausted);
                    }
                    out.push(FlatPtxLine::Label { id: start });
                    out.push(FlatPtxLine::Inst { inst: copy_inst(inst) });
                    out.push(
                        FlatPtxLine::BranchIf { pred: *pred, negated: true, target_label: start },
                    );
                    assert(target == seq![
                        FlatPtxLine::Label { id: start },
                        FlatPtxLine::Inst { inst: *inst },
                        FlatPtxLine::BranchIf { pred: *pred, negated: true, target_label: start },
                    ]);
                    assert(out@ == expected);
                    return Ok(start + 1);
                },
                _ => out.push(FlatPtxLine::Inst { inst: copy_inst(inst) }),
            }
            assert(target == seq![FlatPtxLine::Inst { inst: *inst }]);
            assert(out@ == expected);
            Ok(start)
        },
        KernelStmt::If { cond, then_body, else_body, .. } => {
            if depth == 0 {
                return Err(EmitError::NestingLimit);
            }
            let local = if else_body.is_empty() {
                1u32
            } else {
                2u32
            };
            if start > u32::MAX - local {
                return Err(EmitError::LabelSpaceExhausted);
            }
            out.push(FlatPtxLine::BranchIf { pred: *cond, negated: true, target_label: start });
            let next = lower_body(l, then_body, start + local, depth - 1, out)?;
            if else_body.is_empty() {
                out.push(FlatPtxLine::Label { id: start });
                assert(out@ == expected);
                Ok(next)
            } else {
                let end = start + 1;
                out.push(FlatPtxLine::Branch { target_label: end });
                out.push(FlatPtxLine::Label { id: start });
                let next = lower_body(l, else_body, next, depth - 1, out)?;
                out.push(FlatPtxLine::Label { id: end });
                assert(out@ == expected);
                Ok(next)
            }
        },
        KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body, .. } => {
            if depth == 0 {
                return Err(EmitError::NestingLimit);
            }
            if start > u32::MAX - 2 {
                return Err(EmitError::LabelSpaceExhausted);
            }
            let exit = start + 1;
            out.push(FlatPtxLine::Label { id: start });
            out.push(
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: *cond_pred,
                        op: CmpOp::Lt,
                        lhs_r: *iv,
                        rhs_u32: U32Operand::Reg { reg: *limit },
                    },
                },
            );
            out.push(FlatPtxLine::BranchIf { pred: *cond_pred, negated: true, target_label: exit });
            let next = lower_body(l, body, start + 2, depth - 1, out)?;
            out.push(
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: *iv,
                        lhs_r: *iv,
                        rhs_u32: U32Operand::Imm { val: *step },
                    },
                },
            );
            out.push(FlatPtxLine::Branch { target_label: start });
            out.push(FlatPtxLine::Label { id: exit });
            assert(out@ == expected);
            Ok(next)
        },
    }
}

pub open spec fn spec_label_disjoint_from_symbols(l: CoreLaunch, name: Seq<u8>) -> bool {
    &&& name != l.entry_name@
    &&& forall|i: int| 0 <= i < l.params@.len() ==> name != l.params@[i].name@
    &&& forall|i: int| 0 <= i < l.shared_regions@.len() ==> name != l.shared_regions@[i].name@
}

proof fn lemma_printed_definition(lines: Seq<FlatPtxLine>, j: int, id: u32)
    requires
        machine::spec_labels_unique(lines),
        0 <= j < lines.len(),
        lines[j] == (FlatPtxLine::Label { id }),
    ensures
        spec_only_label_at(lines, spec_label(id), j),
{
    assert forall|k: int| 0 <= k < lines.len() implies (k == j <==> match #[trigger] lines[k] {
        FlatPtxLine::Label { id: other } => spec_label(other) == spec_label(id),
        _ => false,
    }) by {
        if let FlatPtxLine::Label { id: other } = lines[k] {
            lemma_label_injective(other, id);
        }
    }
}

/// Lift numeric branch resolution to the actual canonical tokens and launch namespace.
pub proof fn lemma_printed_label_namespace(l: CoreLaunch, p: KernelProgram, ast: VerifiedPtxModule)
    requires
        spec_program_emittable(l, p),
        spec_ast_refines_program(l, p, ast),
    ensures
        machine::spec_labels_unique(ast.lines@),
        machine::spec_branches_well_scoped(ast.lines@),
        ast.lines@.len() > 0 && ast.lines@.last() == FlatPtxLine::Ret,
        spec_printed_labels_unique_and_scoped(ast.lines@),
        forall|id: u32| spec_label_disjoint_from_symbols(l, #[trigger] spec_label(id)),
{
    lemma_ast_refines_labels_unique_and_scoped(l, p, ast);
    assert forall|id: u32| spec_label_disjoint_from_symbols(l, #[trigger] spec_label(id)) by {
        reveal_byteslit(b"L_DONE");
        lemma_label_form(id);
        assert(spec_label_name(spec_label(id)));
    }
    let lines = ast.lines@;
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Label { id } => spec_only_label_at(lines, spec_label(id), i),
        FlatPtxLine::Branch { target_label }
        | FlatPtxLine::BranchIf { target_label, .. } => spec_unique_printed_target(
            lines,
            spec_label(target_label),
        ),
        _ => true,
    } by {
        match lines[i] {
            FlatPtxLine::Label { id } => lemma_printed_definition(lines, i, id),
            FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => {
                let j = choose|j: int|
                    0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                        id: target_label,
                    });
                lemma_printed_definition(lines, j, target_label);
            },
            _ => {},
        }
    }
}

/// Lower the program to flat control flow. To bound recursion, accept at most
/// `MAX_STMT_DEPTH` nested branches and loops. This does not check execution safety.
pub fn lower_ptx(l: &CoreLaunch, p: &KernelProgram) -> (res: Result<VerifiedPtxModule, EmitError>)
    ensures
        res.is_ok() == spec_program_emittable(*l, *p),
        res.is_ok() ==> spec_ast_refines_program(*l, *p, res->Ok_0),
        res.is_ok() ==> res->Ok_0.lines@ == machine::spec_lower_body(p.body@, 1) + seq![
            FlatPtxLine::Ret,
        ],
        res.is_ok() ==> machine::spec_labels_unique(res->Ok_0.lines@),
        res.is_ok() ==> machine::spec_branches_well_scoped(res->Ok_0.lines@),
        res.is_ok() ==> spec_printed_labels_unique_and_scoped(res->Ok_0.lines@),
        res.is_ok() ==> forall|id: u32|
            spec_label_disjoint_from_symbols(*l, #[trigger] spec_label(id)),
        res.is_ok() ==> res->Ok_0.lines@.len() > 0 && res->Ok_0.lines@.last() == FlatPtxLine::Ret,
{
    broadcast use Seq::add_empty_left;

    check_symbols(l)?;
    let mut out = Vec::new();
    let next_label = lower_body(l, &p.body, 1, MAX_STMT_DEPTH, &mut out)?;
    out.push(FlatPtxLine::Ret);
    assert(out@ =~= machine::spec_lower_body(p.body@, 1) + seq![FlatPtxLine::Ret]);
    let mut entry_name = Vec::new();
    push_bytes(&mut entry_name, &l.entry_name);
    let ast = VerifiedPtxModule {
        target_arch: l.target_arch,
        entry_name,
        maxnreg: l.maxnreg,
        reg_p: p.reg_p_count,
        reg_h: p.reg_h_count,
        reg_r: p.reg_r_count,
        reg_rd: p.reg_rd_count,
        reg_f: p.reg_f_count,
        lines: out,
        next_label,
    };
    proof {
        lemma_printed_label_namespace(*l, *p, ast);
    }
    Ok(ast)
}

fn push_bytes(out: &mut Vec<u8>, src: &[u8])
    ensures
        final(out)@ == old(out)@ + src@,
{
    let mut i = 0;
    while i < src.len()
        invariant
            i <= src.len(),
            out@ == old(out)@ + src@.take(i as int),
        decreases src.len() - i,
    {
        out.push(src[i]);
        assert(out@ =~= old(out)@ + src@.take(i + 1));
        i += 1;
    }
}

// Normalize nested byte appends to the left, just as the encoder writes them.
broadcast proof fn append_bytes(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        #[trigger] (a + (b + c)) == a + b + c,
{
    vstd::seq_lib::lemma_concat_associative(a, b, c);
}

fn push_u64_dec(out: &mut Vec<u8>, n: u64)
    ensures
        final(out)@ == old(out)@ + spec_encode_u64_dec(n),
    decreases n,
{
    if n >= 10 {
        push_u64_dec(out, n / 10);
    }
    out.push(b'0' + (n % 10) as u8);
    assert(out@ =~= old(out)@ + spec_encode_u64_dec(n));
}

fn push_u32_dec(out: &mut Vec<u8>, n: u32)
    ensures
        final(out)@ == old(out)@ + spec_encode_u32_dec(n),
{
    push_u64_dec(out, n as u64);
}

fn push_hex(out: &mut Vec<u8>, n: u64, width: u32)
    ensures
        final(out)@ == old(out)@ + spec_encode_hex(n, width),
        final(out)@.len() == old(out)@.len() + width,
    decreases width,
{
    if width != 0 {
        push_hex(out, n / 16, width - 1);
        let digit = (n % 16) as u8;
        out.push(
            if digit < 10 {
                b'0' + digit
            } else {
                b'a' + digit - 10
            },
        );
    }
    assert(out@ =~= old(out)@ + spec_encode_hex(n, width));
}

fn push_u32_hex8(out: &mut Vec<u8>, n: u32)
    ensures
        final(out)@ == old(out)@ + spec_encode_hex8(n),
{
    push_hex(out, n as u64, 8);
}

fn push_u64_hex16(out: &mut Vec<u8>, n: u64)
    ensures
        final(out)@ == old(out)@ + spec_encode_hex16(n),
{
    push_hex(out, n, 16);
}

fn header(arch: TargetArch) -> (res: &'static [u8])
    ensures
        res@ == spec_header(arch),
        res@.len() > 0,
{
    match arch {
        TargetArch::Sm90 => b".version 8.7\n.target sm_90\n.address_size 64\n",
        TargetArch::Sm90a => b".version 8.7\n.target sm_90a\n.address_size 64\n",
        TargetArch::Sm120 => b".version 8.7\n.target sm_120\n.address_size 64\n",
        TargetArch::Sm120a => b".version 8.7\n.target sm_120a\n.address_size 64\n",
    }
}

enum Operand<'a> {
    R(Reg32),
    Rd(Reg64),
    F(RegF32),
    H(Reg16),
    P(Pred),
    Uint(U32Operand),
    Float(F32Operand),
    Int(u32),
    Long(u64),
    Mask(u32),
    Hex64(u64),
    Flag(bool),
    Pointer(Reg64),
    Shared(Reg32),
    Special(SpecialReg),
    Param(u32),
    ParamAddr(u32),
    Region(u32),
    Barrier(MbarTarget),
    Parity(ParityOperand),
    Tensor(Reg64, &'a [Reg32]),
    Words(&'a [Reg32]),
    Floats(&'a [RegF32]),
}

spec fn spec_operand(l: CoreLaunch, operand: Operand) -> Seq<u8> {
    match operand {
        R(r) => spec_r(r),
        Rd(r) => spec_rd(r),
        H(h) => spec_h(h),
        F(f) => spec_f(f),
        P(p) => spec_p(p),
        Uint(src) => spec_uint(src),
        Float(src) => spec_float(src),
        Int(v) => spec_encode_u32_dec(v),
        Long(v) => spec_encode_u64_dec(v),
        Mask(v) => b"0x"@ + spec_encode_hex8(v),
        Hex64(v) => b"0x"@ + spec_encode_hex16(v),
        Flag(flag) => spec_flag(flag),
        Pointer(r) => spec_pointer(r),
        Shared(r) => spec_shared(r),
        Special(reg) => spec_special(reg),
        Param(id) => spec_param_name(l, id, true),
        ParamAddr(id) => spec_param_name(l, id, false),
        Region(id) => spec_region_name(l, id),
        Barrier(m) => spec_barrier(l, m),
        Parity(p) => spec_parity(p),
        Tensor(desc, coords) => spec_tensor(desc, coords@),
        Words(regs) => spec_words(regs@),
        Floats(regs) => spec_floats(regs@),
    }
}

struct Encoder<'a> {
    launch: &'a CoreLaunch,
    bytes: Vec<u8>,
}

impl<'a> Encoder<'a> {
    spec fn appended(self, before: Self, bytes: Seq<u8>) -> bool {
        self.launch == before.launch && self.bytes@ == before.bytes@ + bytes
    }

    fn text(&mut self, bytes: &[u8])
        ensures
            final(self).appended(*old(self), bytes@),
    {
        push_bytes(&mut self.bytes, bytes);
    }

    fn num(&mut self, n: u32)
        ensures
            final(self).appended(*old(self), spec_encode_u32_dec(n)),
    {
        push_u32_dec(&mut self.bytes, n);
    }

    fn reg(&mut self, prefix: &[u8], id: u32)
        ensures
            final(self).appended(*old(self), prefix@ + spec_encode_u32_dec(id)),
    {
        broadcast use append_bytes;

        self.text(prefix);
        self.num(id);
    }

    fn registers(&mut self, decl: &[u8], count: u32)
        ensures
            final(self).appended(*old(self), spec_encode_registers(decl@, count)),
    {
        broadcast use {append_bytes, Seq::add_empty_right};

        if count != 0 {
            self.text(b"    .reg .");
            self.text(decl);
            self.num(count);
            self.text(b">;\n");
        }
    }

    fn shared_decls(&mut self, external: bool)
        ensures
            final(self).appended(
                *old(self),
                spec_encode_shared(
                    *old(self).launch,
                    external,
                    old(self).launch.shared_regions@.len(),
                ),
            ),
    {
        broadcast use Seq::add_empty_right;

        let launch = self.launch;
        let mut i = 0;
        while i < launch.shared_regions.len()
            invariant
                i <= launch.shared_regions.len(),
                launch == old(self).launch,
                self.appended(*old(self), spec_encode_shared(*launch, external, i as nat)),
            decreases launch.shared_regions.len() - i,
        {
            broadcast use append_bytes;

            let r = &launch.shared_regions[i];
            if r.is_extern == external {
                if external {
                    self.text(b".extern .shared .align ");
                    self.num(r.align_bytes);
                    self.text(b" .b8 ");
                    self.text(&r.name);
                    self.text(b"[];\n");
                } else {
                    self.text(b"    .shared .align ");
                    self.num(r.align_bytes);
                    match r.elem_kind {
                        SharedElemKind::B8 => self.text(b" .b8 "),
                        SharedElemKind::B64 => self.text(b" .b64 "),
                        SharedElemKind::F32 => self.text(b" .f32 "),
                        SharedElemKind::U32 => self.text(b" .u32 "),
                    }
                    self.text(&r.name);
                    self.text(b"[");
                    self.num(r.count);
                    self.text(b"];\n");
                }
            }
            i += 1;
        }
    }

    fn params(&mut self)
        ensures
            final(self).appended(
                *old(self),
                spec_encode_params(*old(self).launch, old(self).launch.params@.len()),
            ),
    {
        broadcast use Seq::add_empty_right;

        let launch = self.launch;
        let mut j = 0;
        while j < launch.params.len()
            invariant
                j <= launch.params.len(),
                launch == old(self).launch,
                self.appended(*old(self), spec_encode_params(*launch, j as nat)),
            decreases launch.params.len() - j,
        {
            broadcast use append_bytes;

            let param = &launch.params[j];
            if j > 0 {
                self.text(b", ");
            }
            match param.kind {
                CoreParamKind::Ptr { .. } | CoreParamKind::PeerPtrTable { .. } => self.text(
                    b".param .u64 ",
                ),
                CoreParamKind::ScalarDim { .. } => self.text(b".param .u32 "),
                CoreParamKind::TensorMap { .. } => self.text(b".param .align 64 .b8 "),
            }
            self.text(&param.name);
            if let CoreParamKind::TensorMap { .. } = param.kind {
                self.text(b"[128]");
            }
            j += 1;
        }
    }

    fn entry(&mut self, ast: &VerifiedPtxModule)
        ensures
            final(self).appended(*old(self), spec_encode_entry(*old(self).launch, *ast)),
    {
        broadcast use append_bytes;

        self.text(b".visible .entry ");
        self.text(&ast.entry_name);
        self.text(b"(");
        self.params();
        self.text(b")\n");
        if let Some(max) = ast.maxnreg {
            self.text(b".maxnreg ");
            self.num(max);
            self.text(b"\n");
        }
        self.text(b"{\n");
        self.registers(b"pred %p<", ast.reg_p);
        self.registers(b"b16 %h<", ast.reg_h);
        self.registers(b"b32 %r<", ast.reg_r);
        self.registers(b"b64 %rd<", ast.reg_rd);
        self.registers(b"f32 %f<", ast.reg_f);
    }

    fn declarations(&mut self, ast: &VerifiedPtxModule)
        ensures
            final(self).appended(*old(self), spec_encode_decls(*old(self).launch, *ast)),
            spec_header(ast.target_arch).len() > 0,
    {
        broadcast use append_bytes;

        self.text(header(ast.target_arch));
        self.shared_decls(true);
        self.entry(ast);
        self.shared_decls(false);
    }

    fn word_list(&mut self, regs: &[Reg32])
        ensures
            final(self).appended(*old(self), spec_words(regs@)),
    {
        broadcast use append_bytes;

        let ghost ids = regs@.map_values(|r: Reg32| r.id);
        self.text(b"{");
        let mut i = 0;
        while i < regs.len()
            invariant
                i <= regs.len(),
                ids == regs@.map_values(|r: Reg32| r.id),
                self.appended(*old(self), spec_encode_reg_list(b"%r"@, ids, i as nat)),
            decreases regs.len() - i,
        {
            broadcast use append_bytes;

            if i != 0 {
                self.text(b", ");
            }
            self.reg(b"%r", regs[i].id);
            i += 1;
        }
        self.text(b"}");
    }

    fn float_list(&mut self, regs: &[RegF32])
        ensures
            final(self).appended(*old(self), spec_floats(regs@)),
    {
        broadcast use append_bytes;

        let ghost ids = regs@.map_values(|r: RegF32| r.id);
        self.text(b"{");
        let mut i = 0;
        while i < regs.len()
            invariant
                i <= regs.len(),
                ids == regs@.map_values(|r: RegF32| r.id),
                self.appended(*old(self), spec_encode_reg_list(b"%f"@, ids, i as nat)),
            decreases regs.len() - i,
        {
            broadcast use append_bytes;

            if i != 0 {
                self.text(b", ");
            }
            self.reg(b"%f", regs[i].id);
            i += 1;
        }
        self.text(b"}");
    }

    fn special(&mut self, reg: SpecialReg)
        ensures
            final(self).appended(*old(self), spec_special(reg)),
    {
        let name: &[u8] = match reg {
            SpecialReg::TidX => b"%tid.x",
            SpecialReg::TidY => b"%tid.y",
            SpecialReg::TidZ => b"%tid.z",
            SpecialReg::LaneId => b"%laneid",
            SpecialReg::CtaIdX => b"%ctaid.x",
            SpecialReg::CtaIdY => b"%ctaid.y",
            SpecialReg::CtaIdZ => b"%ctaid.z",
            SpecialReg::NCtaIdX => b"%nctaid.x",
            SpecialReg::NCtaIdY => b"%nctaid.y",
            SpecialReg::NCtaIdZ => b"%nctaid.z",
        };
        self.text(name);
    }

    fn region(&mut self, id: u32)
        ensures
            final(self).appended(*old(self), spec_region_name(*old(self).launch, id)),
    {
        broadcast use Seq::add_empty_right;

        let l = self.launch;
        if let Some(d) = find_shared_decl(l, id) {
            self.text(&d.name);
        }
    }

    fn operand(&mut self, operand: &Operand)
        ensures
            final(self).appended(*old(self), spec_operand(*old(self).launch, *operand)),
    {
        broadcast use {append_bytes, Seq::add_empty_right};

        match operand {
            R(r)
            | Uint(U32Operand::Reg { reg: r })
            | Parity(ParityOperand::Reg { reg: r }) => self.reg(b"%r", r.id),
            Rd(r) => self.reg(b"%rd", r.id),
            H(h) => self.reg(b"%h", h.id),
            F(f) | Float(F32Operand::Reg { reg: f }) => self.reg(b"%f", f.id),
            P(p) => self.reg(b"%p", p.id),
            Int(n)
            | Uint(U32Operand::Imm { val: n })
            | Parity(ParityOperand::Imm { val: n }) => self.num(*n),
            Long(n) => push_u64_dec(&mut self.bytes, *n),
            Flag(b) => self.text(
                if *b {
                    b"1"
                } else {
                    b"0"
                },
            ),
            Float(F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. }) => {
                self.text(b"0f");
                push_u32_hex8(&mut self.bytes, *bits);
            },
            Mask(n) => {
                self.text(b"0x");
                push_u32_hex8(&mut self.bytes, *n);
            },
            Hex64(n) => {
                self.text(b"0x");
                push_u64_hex16(&mut self.bytes, *n);
            },
            Pointer(r) => {
                self.reg(b"[%rd", r.id);
                self.text(b"]");
            },
            Shared(r) => {
                self.reg(b"[%r", r.id);
                self.text(b"]");
            },
            Special(r) => self.special(*r),
            Param(id) | ParamAddr(id) => {
                let l = self.launch;
                if let Some(name) = param_name(l, *id) {
                    if let Param(_) = operand {
                        self.text(b"[");
                    }
                    self.text(name);
                    if let Param(_) = operand {
                        self.text(b"]");
                    }
                }
            },
            Region(id) => self.region(*id),
            Barrier(m) => {
                self.text(b"[");
                match m {
                    MbarTarget::StaticRegion { region_id } => self.region(*region_id),
                    MbarTarget::AddrReg { addr } => self.reg(b"%r", addr.id),
                }
                self.text(b"]");
            },
            Tensor(desc, coords) => {
                self.reg(b"[%rd", desc.id);
                self.text(b", ");
                self.word_list(coords);
                self.text(b"]");
            },
            Words(regs) => self.word_list(regs),
            Floats(regs) => self.float_list(regs),
        }
    }

    fn next_operand(&mut self, operand: Operand)
        ensures
            final(self).appended(*old(self), b", "@ + spec_operand(*old(self).launch, operand)),
    {
        broadcast use append_bytes;

        self.text(b", ");
        self.operand(&operand);
    }

    fn two_operands(&mut self, name: &[u8], a: Operand, b: Operand)
        ensures
            final(self).appended(
                *old(self),
                spec_two_operands(
                    name@,
                    spec_operand(*old(self).launch, a),
                    spec_operand(*old(self).launch, b),
                ),
            ),
    {
        broadcast use append_bytes;

        self.text(name);
        self.text(b" ");
        self.operand(&a);
        self.next_operand(b);
    }

    fn three_operands(&mut self, name: &[u8], a: Operand, b: Operand, c: Operand)
        ensures
            final(self).appended(
                *old(self),
                spec_three_operands(
                    name@,
                    spec_operand(*old(self).launch, a),
                    spec_operand(*old(self).launch, b),
                    spec_operand(*old(self).launch, c),
                ),
            ),
    {
        broadcast use append_bytes;

        self.two_operands(name, a, b);
        self.next_operand(c);
    }

    fn compare(&mut self, cmp: CmpOp)
        ensures
            final(self).appended(*old(self), spec_compare(cmp)),
    {
        broadcast use append_bytes;

        self.text(b"setp.");
        self.text(
            match cmp {
                CmpOp::Eq => b"eq",
                CmpOp::Ne => b"ne",
                CmpOp::Lt => b"lt",
                CmpOp::Le => b"le",
                CmpOp::Gt => b"gt",
                CmpOp::Ge => b"ge",
            },
        );
    }

    fn matrix(&mut self, load: bool, trans: bool, regs: &[Reg32], addr: Reg32)
        ensures
            final(self).appended(*old(self), spec_matrix(load, trans, regs@, addr)),
    {
        broadcast use append_bytes;

        if load {
            self.text(b"ldmatrix");
        } else {
            self.text(b"stmatrix");
        }
        self.text(b".sync.aligned.m8n8.x");
        push_u64_dec(&mut self.bytes, regs.len() as u64);
        if trans {
            self.text(b".trans");
        }
        if load {
            self.two_operands(b".shared.b16", Words(regs), Shared(addr));
        } else {
            self.two_operands(b".shared.b16", Shared(addr), Words(regs));
        }
    }

    fn label(&mut self, id: u32)
        ensures
            final(self).appended(*old(self), spec_label(id)),
    {
        broadcast use append_bytes;

        if id == 0 {
            self.text(b"L_DONE");
        } else {
            self.text(b"L_");
            self.num(id);
        }
    }

    fn branch_if(&mut self, pred: Pred, negated: bool, label: u32)
        ensures
            final(self).appended(*old(self), spec_branch_if(pred, negated, label)),
    {
        broadcast use append_bytes;

        self.text(b"@");
        if negated {
            self.text(b"!");
        }
        self.reg(b"%p", pred.id);
        self.text(b" bra ");
        self.label(label);
    }
}

impl<'a> Encoder<'a> {
    fn instruction(&mut self, inst: &KernelInst)
        ensures
            final(self).appended(*old(self), spec_encode_inst(*old(self).launch, *inst)),
    {
        // Dispatch only needs the encoding of each operand, not its byte-level expansion.
        hide(spec_two_operands);
        hide(spec_three_operands);
        hide(spec_encode_u64_dec);
        hide(spec_encode_hex);
        hide(spec_r);
        hide(spec_rd);
        hide(spec_f);
        hide(spec_h);
        hide(spec_p);
        hide(spec_words);
        hide(spec_floats);
        hide(spec_param_name);
        hide(spec_region_name);
        hide(spec_special);
        hide(spec_matrix);
        broadcast use append_bytes;

        reveal(spec_encode_inst);
        match inst {
            KernelInst::LoadParamU32 { dst_r, param_id } => self.two_operands(
                b"ld.param.u32",
                R(*dst_r),
                Param(*param_id),
            ),
            KernelInst::LoadParamU64 { dst_rd, param_id } => self.two_operands(
                b"ld.param.u64",
                Rd(*dst_rd),
                Param(*param_id),
            ),
            KernelInst::LoadParamTensorMap { dst_rd, param_id } => self.two_operands(
                b"cvta.param.u64",
                Rd(*dst_rd),
                ParamAddr(*param_id),
            ),
            KernelInst::ReadSpecial { dst_r, reg } => self.two_operands(
                b"mov.u32",
                R(*dst_r),
                Special(*reg),
            ),
            KernelInst::MovU32 { dst_r, src_u32 } => self.two_operands(
                b"mov.u32",
                R(*dst_r),
                Uint(*src_u32),
            ),
            KernelInst::MovF32 { dst_f, src_f32 } => self.two_operands(
                b"mov.f32",
                F(*dst_f),
                Float(*src_f32),
            ),
            KernelInst::SmemBase { dst_r, region_id } => self.two_operands(
                b"mov.u32",
                R(*dst_r),
                Region(*region_id),
            ),
            KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => self.three_operands(
                b"add.u32",
                R(*dst_r),
                R(*lhs_r),
                Uint(*rhs_u32),
            ),
            KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => self.three_operands(
                b"sub.u32",
                R(*dst_r),
                R(*lhs_r),
                Uint(*rhs_u32),
            ),
            KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => self.three_operands(
                b"mul.lo.u32",
                R(*dst_r),
                R(*lhs_r),
                Uint(*rhs_u32),
            ),
            KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
                self.three_operands(b"mad.lo.u32", R(*dst_r), R(*a_r), Uint(*b_u32));
                self.next_operand(R(*c_r));
            },
            KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => self.three_operands(
                b"min.u32",
                R(*dst_r),
                R(*lhs_r),
                R(*rhs_r),
            ),
            KernelInst::ShlB32 { dst_r, src_r, shift } => self.three_operands(
                b"shl.b32",
                R(*dst_r),
                R(*src_r),
                Int(*shift),
            ),
            KernelInst::ShrU32 { dst_r, src_r, shift } => self.three_operands(
                b"shr.u32",
                R(*dst_r),
                R(*src_r),
                Int(*shift),
            ),
            KernelInst::AndB32 { dst_r, src_r, mask } => self.three_operands(
                b"and.b32",
                R(*dst_r),
                R(*src_r),
                Int(*mask),
            ),
            KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => self.three_operands(
                b"xor.b32",
                R(*dst_r),
                R(*lhs_r),
                Uint(*rhs_u32),
            ),
            KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
                self.three_operands(b"selp.u32", R(*dst_r), Uint(*a_u32), Uint(*b_u32));
                self.next_operand(P(*pred));
            },
            KernelInst::CvtU64U32 { dst_rd, src_r } => self.two_operands(
                b"cvt.u64.u32",
                Rd(*dst_rd),
                R(*src_r),
            ),
            KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => self.three_operands(
                b"or.b64",
                Rd(*dst_rd),
                Rd(*src_rd),
                Hex64(*imm64),
            ),
            KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => self.three_operands(
                b"add.u64",
                Rd(*dst_rd),
                Rd(*lhs_rd),
                Rd(*rhs_rd),
            ),
            KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => self.three_operands(
                b"add.u64",
                Rd(*dst_rd),
                Rd(*lhs_rd),
                Long(*imm64),
            ),
            KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => self.three_operands(
                b"mul.wide.u32",
                Rd(*dst_rd),
                R(*lhs_r),
                Uint(*rhs_u32),
            ),
            KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
                self.compare(*op);
                self.three_operands(b".u32", P(*dst_p), R(*lhs_r), Uint(*rhs_u32));
            },
            KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => self.three_operands(
                b"add.rn.f32",
                F(*dst_f),
                F(*lhs_f),
                Float(*rhs_f32),
            ),
            KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => self.three_operands(
                b"sub.rn.f32",
                F(*dst_f),
                F(*lhs_f),
                F(*rhs_f),
            ),
            KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => self.three_operands(
                b"mul.rn.f32",
                F(*dst_f),
                F(*lhs_f),
                Float(*rhs_f32),
            ),
            KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
                self.three_operands(b"fma.rn.f32", F(*dst_f), F(*a_f), F(*b_f));
                self.next_operand(F(*c_f));
            },
            KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => self.three_operands(
                b"max.f32",
                F(*dst_f),
                F(*lhs_f),
                F(*rhs_f),
            ),
            KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
                self.three_operands(b"selp.f32", F(*dst_f), Float(*a_f32), F(*b_f));
                self.next_operand(P(*pred));
            },
            KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz } => {
                let name: &[u8] = if *ftz {
                    b"ex2.approx.ftz.f32"
                } else {
                    b"ex2.approx.f32"
                };
                self.two_operands(name, F(*dst_f), F(*src_f));
            },
            KernelInst::RcpApproxFtzF32 { dst_f, src_f } => self.two_operands(
                b"rcp.approx.ftz.f32",
                F(*dst_f),
                F(*src_f),
            ),
            KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => self.three_operands(
                b"cvt.rn.bf16x2.f32",
                R(*dst_r),
                F(*hi_f),
                F(*lo_f),
            ),
            KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => {
                self.three_operands(b"shfl.sync.bfly.b32", F(*dst_f), F(*src_f), Int(*offset));
                self.next_operand(Int(*clamp));
                self.next_operand(Mask(*membermask));
            },
            KernelInst::LdGlobalF32 { dst_f, addr_rd } => self.two_operands(
                b"ld.global.f32",
                F(*dst_f),
                Pointer(*addr_rd),
            ),
            KernelInst::StGlobalF32 { addr_rd, val_f } => self.two_operands(
                b"st.global.f32",
                Pointer(*addr_rd),
                F(*val_f),
            ),
            KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => {
                self.two_operands(b"ld.global.b16", H(*tmp_h), Pointer(*addr_rd));
                self.two_operands(b";\n    cvt.f32.bf16", F(*dst_f), H(*tmp_h));
            },
            KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => {
                self.two_operands(b"cvt.rn.bf16.f32", H(*tmp_h), F(*val_f));
                self.two_operands(b";\n    st.global.b16", Pointer(*addr_rd), H(*tmp_h));
            },
            KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => self.matrix(
                true,
                *trans,
                dst_r4,
                *addr_r,
            ),
            KernelInst::StMatrixX4B16 { vals_r4, addr_r, trans } => self.matrix(
                false,
                *trans,
                vals_r4,
                *addr_r,
            ),
            KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, mbar, .. } => {
                self.text(b"cp.async.bulk.tensor.");
                push_u64_dec(&mut self.bytes, coords.len() as u64);
                self.three_operands(
                    b"d.shared::cta.global.tile.mbarrier::complete_tx::bytes",
                    Shared(*dst_smem),
                    Tensor(*desc_rd, coords),
                    Barrier(*mbar),
                );
            },
            KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } => {
                self.text(b"cp.async.bulk.tensor.");
                push_u64_dec(&mut self.bytes, coords.len() as u64);
                self.two_operands(
                    b"d.global.shared::cta.tile.bulk_group",
                    Tensor(*desc_rd, coords),
                    Shared(*src_smem),
                );
            },
            KernelInst::BulkCommitGroup => self.text(b"cp.async.bulk.commit_group"),
            KernelInst::BulkWaitGroup { max_pending, read_only } => {
                self.text(b"cp.async.bulk.wait_group");
                if *read_only {
                    self.text(b".read");
                }
                self.text(b" ");
                self.num(*max_pending);
            },
            KernelInst::FenceProxyAsyncSharedCta => self.text(b"fence.proxy.async.shared::cta"),
            KernelInst::BarSync => self.text(b"bar.sync 0"),
            KernelInst::MbarrierInit { target, expected_arrivals } => self.two_operands(
                b"mbarrier.init.shared::cta.b64",
                Barrier(*target),
                Int(*expected_arrivals),
            ),
            KernelInst::FenceMbarrierInitReleaseCluster => self.text(
                b"fence.mbarrier_init.release.cluster",
            ),
            KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => self.two_operands(
                b"mbarrier.arrive.expect_tx.shared::cta.b64 _,",
                Barrier(*target),
                Int(*tx_bytes),
            ),
            KernelInst::MbarrierArrive { target } => {
                self.text(b"mbarrier.arrive.shared::cta.b64 _, ");
                self.operand(&Barrier(*target));
            },
            KernelInst::MbarrierWaitParity { target, parity, pred } => self.three_operands(
                b"mbarrier.try_wait.parity.shared::cta.b64",
                P(*pred),
                Barrier(*target),
                Parity(*parity),
            ),
            KernelInst::SetMaxNReg { regs, is_inc } => {
                self.text(
                    if *is_inc {
                        b"setmaxnreg.inc"
                    } else {
                        b"setmaxnreg.dec"
                    },
                );
                self.text(b".sync.aligned.u32 ");
                self.num(*regs);
            },
            KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
                self.three_operands(
                    b"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
                    Floats(d_f4),
                    Words(a_r4),
                    Words(b_r2),
                );
                self.next_operand(Floats(c_f4));
            },
            KernelInst::WgmmaFence => self.text(b"wgmma.fence.sync.aligned"),
            KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                scale_d,
                trans_a,
                trans_b,
            } => {
                self.text(b"wgmma.mma_async.sync.aligned.m64n");
                self.num(*n_dim);
                self.three_operands(b"k16.f32.bf16.bf16", Floats(d_regs), Rd(*desc_a), Rd(*desc_b));
                self.next_operand(Flag(*scale_d));
                self.text(b", 1, 1");
                self.next_operand(Flag(*trans_a));
                self.next_operand(Flag(*trans_b));
            },
            KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, n_dim, scale_d, trans_b } => {
                self.text(b"wgmma.mma_async.sync.aligned.m64n");
                self.num(*n_dim);
                self.three_operands(b"k16.f32.bf16.bf16", Floats(d_regs), Words(a_r4), Rd(*desc_b));
                self.next_operand(Flag(*scale_d));
                self.text(b", 1, 1");
                self.next_operand(Flag(*trans_b));
            },
            KernelInst::WgmmaCommitGroup => self.text(b"wgmma.commit_group.sync.aligned"),
            KernelInst::WgmmaWaitGroup { max_pending } => {
                self.text(b"wgmma.wait_group.sync.aligned ");
                self.num(*max_pending);
            },
            KernelInst::RsqrtApproxFtzF32 { dst_f, src_f } => self.two_operands(
                b"rsqrt.approx.ftz.f32",
                F(*dst_f),
                F(*src_f),
            ),
            KernelInst::LdGlobalU32 { dst_r, addr_rd } => self.two_operands(
                b"ld.global.u32",
                R(*dst_r),
                Pointer(*addr_rd),
            ),
            KernelInst::StGlobalU32 { addr_rd, val_r } => self.two_operands(
                b"st.global.u32",
                Pointer(*addr_rd),
                R(*val_r),
            ),
            KernelInst::LdGlobalU64 { dst_rd, addr_rd } => self.two_operands(
                b"ld.global.u64",
                Rd(*dst_rd),
                Pointer(*addr_rd),
            ),
            KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => self.two_operands(
                b"ld.acquire.sys.global.u32",
                R(*dst_r),
                Pointer(*addr_rd),
            ),
            KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => self.two_operands(
                b"st.release.sys.global.u32",
                Pointer(*addr_rd),
                R(*val_r),
            ),
        }
    }

    fn line(&mut self, line: &FlatPtxLine)
        ensures
            final(self).appended(*old(self), spec_encode_line(*old(self).launch, *line)),
    {
        broadcast use append_bytes;

        if !matches!(line, FlatPtxLine::Label { .. }) {
            self.text(b"    ");
        }
        match line {
            FlatPtxLine::Label { id } => {
                self.label(*id);
                self.text(b":\n");
                return;
            },
            FlatPtxLine::Inst { inst } => self.instruction(inst),
            FlatPtxLine::Branch { target_label } => {
                self.text(b"bra ");
                self.label(*target_label);
            },
            FlatPtxLine::BranchIf { pred, negated, target_label } => self.branch_if(
                *pred,
                *negated,
                *target_label,
            ),
            FlatPtxLine::Ret => self.text(b"ret"),
        }
        self.text(b";\n");
    }

    fn lines(&mut self, lines: &[FlatPtxLine])
        ensures
            final(self).appended(*old(self), spec_encode_lines(*old(self).launch, lines@)),
    {
        broadcast use Seq::add_empty_right;

        let mut i = 0;
        while i < lines.len()
            invariant
                i <= lines.len(),
                self.appended(
                    *old(self),
                    spec_encode_lines(*old(self).launch, lines@.take(i as int)),
                ),
            decreases lines.len() - i,
        {
            broadcast use append_bytes;

            self.line(&lines[i]);
            assert(lines@.take(i + 1).drop_last() =~= lines@.take(i as int));
            i += 1;
        }
        assert(lines@.take(i as int) =~= lines@);
    }
}

pub open spec fn spec_header_prefix(bytes: Seq<u8>, arch: TargetArch) -> bool {
    let prefix = spec_header(arch);
    prefix.len() <= bytes.len() && bytes.take(prefix.len() as int) == prefix
}

// Refinement compares vector operands by contents rather than allocation identity.
// The encoder only reads those contents, so every refinement gives the same bytes.
proof fn lemma_line_encoding(l: CoreLaunch, line: FlatPtxLine)
    ensures
        spec_encode_line(l, line) == spec_encode_line(l, spec_line_value(line)),
{
    reveal(spec_encode_inst);
    if let FlatPtxLine::Inst { inst } = line {
        match inst {
            KernelInst::TmaLoadG2S { coords, .. } | KernelInst::TmaStoreS2G { coords, .. } => {
                assert(exists|v: Arc<Vec<Reg32>>| v@ == coords@);
            },
            KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
            | KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => {
                assert(exists|v: Arc<Vec<RegF32>>| v@ == d_regs@);
            },
            _ => {},
        }
    }
}

proof fn lemma_lines_encoding(l: CoreLaunch, lines: Seq<FlatPtxLine>)
    ensures
        spec_encode_lines(l, lines) == spec_encode_lines(l, spec_line_values(lines)),
    decreases lines.len(),
{
    let values = spec_line_values(lines);
    assert(values.len() == lines.len());
    if lines.len() > 0 {
        assert(values.last() == spec_line_value(lines.last()));
        assert(values.drop_last() =~= spec_line_values(lines.drop_last()));
        lemma_line_encoding(l, lines.last());
        lemma_lines_encoding(l, lines.drop_last());
    }
}

pub proof fn lemma_same_encoding(
    l: CoreLaunch,
    p: KernelProgram,
    a: VerifiedPtxModule,
    b: VerifiedPtxModule,
)
    requires
        spec_ast_refines_program(l, p, a),
        spec_ast_refines_program(l, p, b),
    ensures
        spec_encode_ptx_module(l, a) == spec_encode_ptx_module(l, b),
{
    lemma_lines_encoding(l, a.lines@);
    lemma_lines_encoding(l, b.lines@);
}

/// Encode the given launch and program. Success is structural, not authorization to assemble.
pub fn encode_ptx(l: &CoreLaunch, p: &KernelProgram) -> (res: Result<Vec<u8>, EmitError>)
    ensures
        res.is_ok() == spec_program_emittable(*l, *p),
        res.is_ok() ==> (res->Ok_0)@.len() > 0,
        res.is_ok() ==> spec_header_prefix((res->Ok_0)@, l.target_arch),
        res is Ok ==> spec_ptx_refines_program(*l, *p, res->Ok_0@),
        res.is_ok() ==> exists|ast: VerifiedPtxModule|
            {
                &&& spec_ast_refines_program(*l, *p, ast)
                &&& (res->Ok_0)@ == #[trigger] spec_encode_ptx_module(*l, ast)
            },
{
    let (_, bytes) = lower_and_encode_ptx(l, p)?;
    Ok(bytes)
}

// Return the very module that supplied the declarations and instructions to the encoder.
/// Lower once and retain the exact module whose bytes were emitted.
pub fn lower_and_encode_ptx(l: &CoreLaunch, p: &KernelProgram) -> (res: Result<
    (VerifiedPtxModule, Vec<u8>),
    EmitError,
>)
    ensures
        res.is_ok() == spec_program_emittable(*l, *p),
        res.is_ok() ==> ({
            let (ast, bytes) = res->Ok_0;
            &&& spec_ast_refines_program(*l, *p, ast)
            &&& ast.lines@ == machine::spec_lower_body(p.body@, 1) + seq![FlatPtxLine::Ret]
            &&& bytes@ == spec_encode_ptx_module(*l, ast)
            &&& bytes@.len() > 0 && spec_header_prefix(bytes@, l.target_arch)
            &&& spec_ptx_refines_program(*l, *p, bytes@)
        }),
{
    broadcast use Seq::add_empty_left;

    let ast = lower_ptx(l, p)?;
    let mut enc = Encoder { launch: l, bytes: Vec::new() };
    enc.declarations(&ast);
    enc.lines(&ast.lines);
    enc.text(b"}\n");
    assert(enc.bytes@ == spec_encode_ptx_module(*l, ast));
    proof {
        lemma_ptx_refines_program(*l, *p, ast, enc.bytes@);
    }
    let ghost prefix = spec_header(ast.target_arch);
    assert(enc.bytes@.take(prefix.len() as int) =~= prefix);
    Ok((ast, enc.bytes))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::Write;
    use std::process::{Command, Stdio};
    use verikernel_model::launch::{CoreTensorMapDecl, DimExpr, SwizzleKind};
    use KernelInst::*;

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn p(id: u32) -> Pred {
        Pred { id }
    }
    fn inst(inst: KernelInst) -> KernelStmt {
        KernelStmt::Inst { site_id: 0, inst }
    }

    fn launch(target_arch: TargetArch) -> CoreLaunch {
        CoreLaunch {
            entry_name: b"contract_tile".to_vec(),
            target_arch,
            block: [128, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 16,
            dynamic_smem_bytes: 4096,
            max_smem_limit: 65536,
            maxnreg: Some(96),
            params: vec![
                CoreParamDecl {
                    param_id: 5,
                    name: b"out_ptr".to_vec(),
                    kind: CoreParamKind::Ptr { buf_id: 2 },
                },
                CoreParamDecl {
                    param_id: 8,
                    name: b"tiles".to_vec(),
                    kind: CoreParamKind::ScalarDim { dim_id: 2 },
                },
                CoreParamDecl {
                    param_id: 11,
                    name: b"tmap".to_vec(),
                    kind: CoreParamKind::TensorMap { map_id: 3 },
                },
            ],
            tensor_maps: vec![CoreTensorMapDecl {
                map_id: 3,
                buf_id: 0,
                box_dims: vec![64, 32],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor128B,
                oob_zero: true,
            }],
            shared_regions: vec![
                CoreSharedDecl {
                    region_id: 2,
                    name: b"tile".to_vec(),
                    align_bytes: 1024,
                    elem_bytes: 1,
                    count: 4096,
                    is_extern: true,
                    elem_kind: SharedElemKind::B8,
                },
                CoreSharedDecl {
                    region_id: 4,
                    name: b"ready".to_vec(),
                    align_bytes: 16,
                    elem_bytes: 8,
                    count: 1,
                    is_extern: false,
                    elem_kind: SharedElemKind::B64,
                },
            ],
        }
    }

    fn program(body: Vec<KernelStmt>) -> KernelProgram {
        KernelProgram {
            reg_p_count: 3,
            reg_h_count: 1,
            reg_r_count: 12,
            reg_rd_count: 5,
            reg_f_count: 8,
            body,
        }
    }

    fn assemble(l: &CoreLaunch, p: &KernelProgram, arch: &str) -> String {
        let bytes = encode_ptx(l, p).unwrap();
        assert!(bytes.is_ascii());
        let mut child = Command::new("ptxas")
            .args(["-v", "-arch", arch, "/dev/stdin", "-o", "/dev/null"])
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("ptxas must be installed");
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let result = child.wait_with_output().unwrap();
        let log = String::from_utf8_lossy(&result.stderr);
        let text = String::from_utf8(bytes).unwrap();
        assert!(result.status.success(), "{log}\n{text}");
        assert!(
            log.contains("0 bytes spill stores, 0 bytes spill loads"),
            "{log}"
        );
        assert!(text.ends_with("    ret;\n}\n"));
        text
    }

    fn load_tile() -> Vec<KernelStmt> {
        let target = MbarTarget::StaticRegion { region_id: 4 };
        vec![
            inst(LoadParamU64 {
                dst_rd: rd(0),
                param_id: 5,
            }),
            inst(LoadParamU32 {
                dst_r: r(0),
                param_id: 8,
            }),
            inst(LoadParamTensorMap {
                dst_rd: rd(1),
                param_id: 11,
            }),
            inst(ReadSpecial {
                dst_r: r(1),
                reg: SpecialReg::TidX,
            }),
            inst(SmemBase {
                dst_r: r(2),
                region_id: 2,
            }),
            inst(MovU32 {
                dst_r: r(3),
                src_u32: U32Operand::Imm { val: 0 },
            }),
            inst(SetpU32 {
                dst_p: p(0),
                op: CmpOp::Eq,
                lhs_r: r(1),
                rhs_u32: U32Operand::Imm { val: 0 },
            }),
            KernelStmt::If {
                site_id: 1,
                cond: p(0),
                then_body: vec![
                    inst(MbarrierInit {
                        target,
                        expected_arrivals: 1,
                    }),
                    inst(FenceMbarrierInitReleaseCluster),
                    inst(MbarrierArriveExpectTx {
                        target,
                        tx_bytes: 4096,
                    }),
                    inst(TmaLoadG2S {
                        map_id: 3,
                        desc_rd: rd(1),
                        dst_smem: r(2),
                        coords: vec![r(3), r(3)].into(),
                        mbar: target,
                    }),
                ],
                else_body: vec![],
            },
            inst(BarSync),
            inst(MbarrierWaitParity {
                target,
                parity: ParityOperand::Imm { val: 0 },
                pred: p(1),
            }),
            inst(MadLoU32 {
                dst_r: r(10),
                a_r: r(1),
                b_u32: U32Operand::Imm { val: 16 },
                c_r: r(2),
            }),
            inst(LdMatrixX4B16 {
                dst_r4: [r(4), r(5), r(6), r(7)],
                addr_r: r(10),
                trans: false,
            }),
            inst(MulWideU32 {
                dst_rd: rd(4),
                lhs_r: r(1),
                rhs_u32: U32Operand::Imm { val: 4 },
            }),
            inst(AddU64 {
                dst_rd: rd(0),
                lhs_rd: rd(0),
                rhs_rd: rd(4),
            }),
        ]
    }

    #[test]
    fn assemble_sm120a_mma() {
        let mut body = load_tile();
        body.push(inst(LdMatrixX4B16 {
            dst_r4: [r(8), r(9), r(2), r(3)],
            addr_r: r(10),
            trans: true,
        }));
        for id in 4..8 {
            body.push(inst(MovF32 {
                dst_f: f(id),
                src_f32: F32Operand::Bits { bits: 0x3f80_0000 },
            }));
        }
        body.extend([
            inst(MmaSyncBf16M16N8K16 {
                d_f4: [f(0), f(1), f(2), f(3)],
                a_r4: [r(4), r(5), r(6), r(7)],
                b_r2: [r(8), r(9)],
                c_f4: [f(4), f(5), f(6), f(7)],
            }),
            inst(ShflSyncBflyF32 {
                dst_f: f(0),
                src_f: f(0),
                offset: 1,
                clamp: 31,
                membermask: u32::MAX,
            }),
            inst(StGlobalF32AsBf16 {
                addr_rd: rd(0),
                tmp_h: Reg16 { id: 0 },
                val_f: f(0),
            }),
            inst(StMatrixX4B16 {
                addr_r: r(10),
                vals_r4: [r(4), r(5), r(6), r(7)],
                trans: true,
            }),
            inst(FenceProxyAsyncSharedCta),
            inst(BarSync),
            KernelStmt::If {
                site_id: 2,
                cond: p(0),
                then_body: vec![
                    inst(TmaStoreS2G {
                        map_id: 3,
                        desc_rd: rd(1),
                        coords: vec![r(3), r(3)].into(),
                        src_smem: r(2),
                    }),
                    inst(BulkCommitGroup),
                    inst(BulkWaitGroup {
                        max_pending: 0,
                        read_only: true,
                    }),
                ],
                else_body: vec![],
            },
        ]);
        let text = assemble(&launch(TargetArch::Sm120a), &program(body), "sm_120a");
        assert!(text.starts_with(".version 8.7\n.target sm_120a\n.address_size 64\n.extern .shared .align 1024 .b8 tile[];\n.visible .entry contract_tile(.param .u64 out_ptr, .param .u32 tiles, .param .align 64 .b8 tmap[128])\n.maxnreg 96\n{\n"));
        assert!(text.contains("mov.f32 %f4, 0f3f800000;"));
        assert!(text.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%f4, %f5, %f6, %f7};"));
        assert!(text.contains("shfl.sync.bfly.b32 %f0, %f0, 1, 31, 0xffffffff;"));
        assert!(!text.contains("L_DONE"));
    }

    #[test]
    fn assemble_sm90a_wgmma() {
        let mut body = load_tile();
        let d = [f(0), f(1), f(2), f(3)];
        body.extend([
            inst(ShrU32 {
                dst_r: r(11),
                src_r: r(2),
                shift: 4,
            }),
            inst(CvtU64U32 {
                dst_rd: rd(2),
                src_r: r(11),
            }),
            inst(OrB64Imm {
                dst_rd: rd(2),
                src_rd: rd(2),
                imm64: 0x4000_0040_0001_0000,
            }),
            inst(AddU64Imm {
                dst_rd: rd(3),
                lhs_rd: rd(2),
                imm64: 128,
            }),
            inst(WgmmaFence),
            inst(WgmmaMmaAsyncSsBf16 {
                d_regs: d.to_vec().into(),
                desc_a: rd(2),
                desc_b: rd(3),
                n_dim: 8,
                scale_d: false,
                trans_a: false,
                trans_b: true,
            }),
            inst(WgmmaMmaAsyncRsBf16 {
                d_regs: d.to_vec().into(),
                a_r4: [r(4), r(5), r(6), r(7)],
                desc_b: rd(3),
                n_dim: 8,
                scale_d: true,
                trans_b: false,
            }),
            inst(WgmmaCommitGroup),
            inst(WgmmaWaitGroup { max_pending: 0 }),
            inst(StGlobalF32 {
                addr_rd: rd(0),
                val_f: f(0),
            }),
        ]);
        let text = assemble(&launch(TargetArch::Sm90a), &program(body), "sm_90a");
        assert!(text.starts_with(".version 8.7\n.target sm_90a\n.address_size 64\n"));
        assert!(text.contains("or.b64 %rd2, %rd2, 0x4000004000010000;"));
        assert!(text.contains("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd2, %rd3, 0, 1, 1, 0, 1;"));
        assert!(text.contains("{%r4, %r5, %r6, %r7}, %rd3, 1, 1, 1, 0;"));
    }

    #[test]
    fn assemble_wgmma_non_power_of_two_width() {
        let mut body = load_tile();
        body.extend([
            inst(WgmmaFence),
            inst(WgmmaMmaAsyncRsBf16 {
                d_regs: (0..12).rev().map(f).collect::<Vec<_>>().into(),
                a_r4: [r(4), r(5), r(6), r(7)],
                desc_b: rd(1),
                n_dim: 24,
                scale_d: false,
                trans_b: false,
            }),
            inst(WgmmaCommitGroup),
            inst(WgmmaWaitGroup { max_pending: 7 }),
            inst(WgmmaWaitGroup { max_pending: 0 }),
            inst(StGlobalF32 {
                addr_rd: rd(0),
                val_f: f(11),
            }),
        ]);
        let mut p = program(body);
        p.reg_f_count = 12;
        let text = assemble(&launch(TargetArch::Sm90a), &p, "sm_90a");
        assert!(text.contains("m64n24k16.f32.bf16.bf16 {%f11, %f10, %f9"));
        assert!(text.contains("wgmma.wait_group.sync.aligned 7;"));
    }

    #[test]
    fn lowering_shares_operands_but_encoding_is_independent_of_allocation() {
        let launch = launch(TargetArch::Sm90a);
        let load = Arc::new(vec![r(3), r(3)]);
        let store = Arc::new(vec![r(4), r(2)]);
        let ss = Arc::new(vec![f(6), f(3), f(5), f(0)]);
        let rs = Arc::new(vec![f(2), f(0), f(3), f(1)]);
        let p = program(vec![
            inst(TmaLoadG2S {
                map_id: 3,
                desc_rd: rd(1),
                dst_smem: r(2),
                coords: load.clone(),
                mbar: MbarTarget::StaticRegion { region_id: 4 },
            }),
            inst(TmaStoreS2G {
                map_id: 3,
                desc_rd: rd(1),
                coords: store.clone(),
                src_smem: r(2),
            }),
            inst(WgmmaMmaAsyncSsBf16 {
                d_regs: ss.clone(),
                desc_a: rd(2),
                desc_b: rd(3),
                n_dim: 8,
                scale_d: false,
                trans_a: false,
                trans_b: true,
            }),
            inst(WgmmaMmaAsyncRsBf16 {
                d_regs: rs.clone(),
                a_r4: [r(4), r(5), r(6), r(7)],
                desc_b: rd(3),
                n_dim: 8,
                scale_d: true,
                trans_b: false,
            }),
        ]);
        let (ast, bytes) = lower_and_encode_ptx(&launch, &p).unwrap();
        use FlatPtxLine::{Inst, Ret};
        assert!(matches!(ast.lines.as_slice(), [
            Inst { inst: TmaLoadG2S { coords: a, .. } },
            Inst { inst: TmaStoreS2G { coords: b, .. } },
            Inst { inst: WgmmaMmaAsyncSsBf16 { d_regs: c, .. } },
            Inst { inst: WgmmaMmaAsyncRsBf16 { d_regs: d, .. } },
            Ret,
        ] if Arc::ptr_eq(a, &load) && Arc::ptr_eq(b, &store)
            && Arc::ptr_eq(c, &ss) && Arc::ptr_eq(d, &rs)));
        let wire = crate::freeze_program(&p).unwrap();
        let decoded = crate::read_program(&wire).unwrap();
        assert_eq!(decoded, p);
        assert_eq!(crate::freeze_program(&decoded).unwrap(), wire);
        assert_eq!(encode_ptx(&launch, &decoded).unwrap(), bytes);
        let text = String::from_utf8(bytes).unwrap();
        for operands in [
            "{%r3, %r3}",
            "{%r4, %r2}",
            "{%f6, %f3, %f5, %f0}",
            "{%f2, %f0, %f3, %f1}",
        ] {
            assert!(text.contains(operands), "{text}");
        }
    }

    #[test]
    fn encoder_label_uses_reserved_decimal_tokens() {
        let l = launch(TargetArch::Sm90);
        for (id, token) in [
            (0, "L_DONE"),
            (1, "L_1"),
            (9, "L_9"),
            (10, "L_10"),
            (u32::MAX, "L_4294967295"),
        ] {
            let mut enc = Encoder {
                launch: &l,
                bytes: vec![],
            };
            enc.label(id);
            assert_eq!(enc.bytes, token.as_bytes());
            assert!(!valid_symbol(&enc.bytes));
        }
    }

    #[test]
    fn nested_control_flow_has_fresh_closed_labels() {
        let body = vec![KernelStmt::If {
            site_id: 0,
            cond: p(0),
            then_body: vec![KernelStmt::WhileLtU32 {
                site_id: 1,
                iv: r(0),
                limit: r(1),
                step: 16,
                cond_pred: p(1),
                loop_state_u32: vec![],
                loop_state_f32: vec![],
                body: vec![inst(MbarrierWaitParity {
                    target: MbarTarget::AddrReg { addr: r(2) },
                    parity: ParityOperand::Reg { reg: r(3) },
                    pred: p(2),
                })],
            }],
            else_body: vec![inst(BarSync)],
        }];
        let l = launch(TargetArch::Sm90);
        let prog = program(body);
        let ast = lower_ptx(&l, &prog).unwrap();
        let mut labels = BTreeSet::new();
        let mut targets = BTreeSet::new();
        for line in &ast.lines {
            match line {
                FlatPtxLine::Label { id } => assert!(*id < ast.next_label && labels.insert(*id)),
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    targets.insert(*target_label);
                }
                _ => {}
            }
        }
        assert_eq!(labels, targets);
        assert_eq!(labels.len(), 5);
        assert_eq!(
            encode_ptx(&l, &prog).unwrap(),
            concat!(
                ".version 8.7\n.target sm_90\n.address_size 64\n",
                ".extern .shared .align 1024 .b8 tile[];\n",
                ".visible .entry contract_tile(.param .u64 out_ptr, .param .u32 tiles, ",
                ".param .align 64 .b8 tmap[128])\n.maxnreg 96\n{\n",
                "    .reg .pred %p<3>;\n    .reg .b16 %h<1>;\n    .reg .b32 %r<12>;\n",
                "    .reg .b64 %rd<5>;\n    .reg .f32 %f<8>;\n",
                "    .shared .align 16 .b64 ready[1];\n",
                "    @!%p0 bra L_1;\nL_3:\n    setp.lt.u32 %p1, %r0, %r1;\n    @!%p1 bra L_4;\n",
                "L_5:\n    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r2], %r3;\n    @!%p2 bra L_5;\n",
                "    add.u32 %r0, %r0, 16;\n    bra L_3;\nL_4:\n    bra L_2;\n",
                "L_1:\n    bar.sync 0;\nL_2:\n    ret;\n}\n"
            )
            .as_bytes()
        );

        let mut l = l;
        l.entry_name = b"L_foo".to_vec();
        l.params[0].name = b"L__1".to_vec();
        let text = String::from_utf8(encode_ptx(&l, &prog).unwrap()).unwrap();
        assert!(text.contains(".entry L_foo(.param .u64 L__1,"));
        for id in targets {
            assert_eq!(text.matches(&format!("\nL_{id}:\n")).count(), 1);
            assert!(text.contains(&format!(" bra L_{id};\n")));
        }
    }

    #[test]
    fn lowering_bounds_nested_control_flow_without_a_prior_validation_pass() {
        let l = launch(TargetArch::Sm90);
        let mut prog = program(vec![inst(BarSync)]);
        for site_id in 0..=MAX_STMT_DEPTH {
            prog.body = vec![KernelStmt::If {
                site_id,
                cond: p(0),
                then_body: vec![],
                else_body: prog.body,
            }];
            if site_id + 1 == MAX_STMT_DEPTH {
                assert!(encode_ptx(&l, &prog).is_ok());
            }
        }
        assert_eq!(lower_ptx(&l, &prog), Err(EmitError::NestingLimit));
        assert_eq!(encode_ptx(&l, &prog), Err(EmitError::NestingLimit));
    }

    #[test]
    fn encoding_tracks_the_supplied_launch_and_instruction() {
        let mut l = launch(TargetArch::Sm90);
        let mut prog = program(vec![inst(LoadParamU64 {
            dst_rd: rd(0),
            param_id: 5,
        })]);
        let first = String::from_utf8(encode_ptx(&l, &prog).unwrap()).unwrap();
        assert!(first.contains("ld.param.u64 %rd0, [out_ptr];"));
        l.params[0].name = b"other_ptr".to_vec();
        prog.body[0] = inst(LoadParamU64 {
            dst_rd: rd(1),
            param_id: 5,
        });
        let second = String::from_utf8(encode_ptx(&l, &prog).unwrap()).unwrap();
        assert!(second.contains("ld.param.u64 %rd1, [other_ptr];"));
        assert!(!second.contains("out_ptr"));
    }

    #[test]
    fn encode_ptx_preserves_explicit_f32_rounding() {
        let body = vec![
            inst(MulRnF32 {
                dst_f: f(0),
                lhs_f: f(0),
                rhs_f32: F32Operand::Bits { bits: 0x3f7ffffe },
            }),
            inst(AddRnF32 {
                dst_f: f(1),
                lhs_f: f(0),
                rhs_f32: F32Operand::Reg { reg: f(2) },
            }),
            inst(SubRnF32 {
                dst_f: f(2),
                lhs_f: f(1),
                rhs_f: f(0),
            }),
        ];
        let bytes = encode_ptx(&launch(TargetArch::Sm120a), &program(body)).unwrap();
        assert!(bytes.ends_with(
            concat!(
                "    mul.rn.f32 %f0, %f0, 0f3f7ffffe;\n",
                "    add.rn.f32 %f1, %f0, %f2;\n",
                "    sub.rn.f32 %f2, %f1, %f0;\n    ret;\n}\n"
            )
            .as_bytes()
        ));
    }

    #[test]
    fn literal_widths_and_label_exhaustion() {
        let l = launch(TargetArch::Sm120);
        let mut out = vec![];
        let wait = inst(MbarrierWaitParity {
            target: MbarTarget::StaticRegion { region_id: 4 },
            parity: ParityOperand::Imm { val: 1 },
            pred: p(0),
        });
        assert_eq!(
            lower_stmt(&l, &wait, u32::MAX - 1, MAX_STMT_DEPTH, &mut out),
            Ok(u32::MAX)
        );
        assert_eq!(
            lower_stmt(&l, &wait, u32::MAX, MAX_STMT_DEPTH, &mut out),
            Err(EmitError::LabelSpaceExhausted)
        );
        let body = vec![
            inst(MovU32 {
                dst_r: r(0),
                src_u32: U32Operand::Imm { val: u32::MAX },
            }),
            inst(MovF32 {
                dst_f: f(0),
                src_f32: F32Operand::Bits { bits: 0xab },
            }),
            inst(MovF32 {
                dst_f: f(0),
                src_f32: F32Operand::Rounded {
                    value: Constant::InvSqrt { n: 128 },
                    bits: 0x3db5_04f3,
                },
            }),
            inst(AddU64Imm {
                dst_rd: rd(1),
                lhs_rd: rd(0),
                imm64: u64::MAX,
            }),
            inst(OrB64Imm {
                dst_rd: rd(2),
                src_rd: rd(1),
                imm64: 0xcdef,
            }),
        ];
        let text = String::from_utf8(encode_ptx(&l, &program(body)).unwrap()).unwrap();
        assert!(text.starts_with(".version 8.7\n.target sm_120\n.address_size 64\n"));
        assert!(text.ends_with(concat!(
            "    mov.u32 %r0, 4294967295;\n    mov.f32 %f0, 0f000000ab;\n",
            "    mov.f32 %f0, 0f3db504f3;\n",
            "    add.u64 %rd1, %rd0, 18446744073709551615;\n",
            "    or.b64 %rd2, %rd1, 0x000000000000cdef;\n    ret;\n}\n"
        )));
    }

    #[test]
    fn reject_unencodable_input() {
        let reject = |l, body, err| {
            let prog = program(body);
            assert_eq!(lower_ptx(&l, &prog), Err(err));
            assert_eq!(encode_ptx(&l, &prog), Err(err));
        };
        let mut l = launch(TargetArch::Sm120);
        l.entry_name = b"1invalid".to_vec();
        reject(l, vec![], EmitError::InvalidEntryName);
        let mut l = launch(TargetArch::Sm120);
        l.params[0].name = b"param;\nret".to_vec();
        reject(l, vec![], EmitError::InvalidSymbolName);
        let mut l = launch(TargetArch::Sm90);
        l.entry_name = b"L_1".to_vec();
        reject(l, vec![], EmitError::InvalidEntryName);
        let mut l = launch(TargetArch::Sm90);
        l.params[0].name = b"L_1".to_vec();
        reject(l, vec![], EmitError::InvalidSymbolName);
        let mut l = launch(TargetArch::Sm90);
        l.shared_regions[1].name = b"L_1".to_vec();
        reject(l, vec![], EmitError::InvalidSymbolName);
        for reserved in [b"L_DONE".as_slice(), b"L_1", b"L_4294967294"] {
            let mut l = launch(TargetArch::Sm90);
            l.shared_regions[0].name = reserved.to_vec();
            reject(l, vec![], EmitError::InvalidSymbolName);
        }
        let mut l = launch(TargetArch::Sm90);
        l.tensor_maps.clear();
        reject(l, vec![], EmitError::UnknownTensorMapId);
        let bad = [
            (
                LoadParamU64 {
                    dst_rd: rd(0),
                    param_id: 6,
                },
                EmitError::UnknownParamId,
            ),
            (
                SmemBase {
                    dst_r: r(0),
                    region_id: 3,
                },
                EmitError::UnknownRegionId,
            ),
            (
                TmaStoreS2G {
                    map_id: 0,
                    desc_rd: rd(0),
                    coords: vec![r(0), r(1)].into(),
                    src_smem: r(2),
                },
                EmitError::UnknownTensorMapId,
            ),
            (
                TmaStoreS2G {
                    map_id: 3,
                    desc_rd: rd(0),
                    coords: vec![r(0)].into(),
                    src_smem: r(2),
                },
                EmitError::InvalidTmaRank,
            ),
            (
                WgmmaMmaAsyncSsBf16 {
                    d_regs: vec![f(0)].into(),
                    desc_a: rd(0),
                    desc_b: rd(1),
                    n_dim: 8,
                    scale_d: false,
                    trans_a: false,
                    trans_b: false,
                },
                EmitError::InvalidWgmmaShape,
            ),
        ];
        for (instruction, error) in bad {
            reject(launch(TargetArch::Sm90a), vec![inst(instruction)], error);
        }
    }
}
