//! Generalized ABI, shared-memory layout, program validity, 1D-3D symbolic grid geometry,
//! and constructive physical binding checks for `verikernel_model::satisfaction::general`.
use crate::access::same_bytes;
use crate::operands::validate_program_regs_and_arch;
use crate::profile::hw_profile;
use verikernel_format::emit::{byte_in_range, wgmma_bf16_shape};
use verikernel_format::encoding_lemmas::*;
use verikernel_model::effects::element;
use verikernel_model::encoding::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{placement, *};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general;
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{DimBound, Extent, OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

fn valid_symbol(name: &[u8]) -> (ok: bool)
    ensures
        ok == kernel_symbol(name@),
{
    if name.is_empty() || (name.len() == 1 && name[0] == b'_') || (name.len() >= 2 && name[0]
        == b'L' && name[1] == b'_') {
        return false;
    }
    let mut i = 0usize;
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

fn align_up_u64(n: u64, align: u64) -> (out: Option<u64>)
    requires
        align > 0,
    ensures
        out is Some ==> {
            let v = out->Some_0;
            &&& v as nat == placement::align_up(n as nat, align as nat)
            &&& v >= n
            &&& v % align == 0
        },
{
    let added = n.checked_add(align - 1)?;
    let q = added / align;
    let res = q.checked_mul(align)?;
    proof {
        lemma_fundamental_div_mod(added as int, align as int);
        lemma_mod_bound(added as int, align as int);
        lemma_mod_multiples_basic(q as int, align as int);
        assert(res as int == (align as int) * (q as int)) by (nonlinear_arith)
            requires
                res as int == (q as int) * (align as int),
        ;
        assert(res as int >= n as int);
        assert((res as int) % (align as int) == 0);
    }
    Some(res)
}

fn elem_kind_width(kind: SharedElemKind) -> (w: u32)
    ensures
        w as nat == placement::elem_kind_bytes(kind),
{
    match kind {
        SharedElemKind::B8 => 1,
        SharedElemKind::B64 => 8,
        SharedElemKind::F32 => 4,
        SharedElemKind::U32 => 4,
    }
}

fn align_is_valid(a: u32) -> (ok: bool)
    ensures
        ok == placement::align_valid(a),
{
    a == 16 || a == 32 || a == 64 || a == 128 || a == 256 || a == 512 || a == 1024
}

fn elem_supported(d: Storage) -> (ok: bool)
    ensures
        ok == element::supported(d),
{
    matches!(d, Storage::F32 | Storage::Bf16)
}

fn elem_width_u64(d: Storage) -> (w: u64)
    requires
        element::supported(d),
    ensures
        w as nat == element::width(d),
        w == 2 || w == 4,
{
    match d {
        Storage::Bf16 => 2,
        Storage::F32 => 4,
        _ => 4,
    }
}

/// Verify `placement::general_shared(l)` for static + optional `.extern .shared` regions.
pub fn check_general_shared(l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> placement::general_shared(l),
{
    let caps = hw_profile(l.target_arch).caps;
    if l.max_smem_limit > caps.max_smem_bytes {
        return false;
    }
    if (l.static_smem_bytes as u64) + (l.dynamic_smem_bytes as u64) > (l.max_smem_limit as u64) {
        return false;
    }
    let ds = &l.shared_regions;
    let mut static_end: u64 = 0;
    let mut seen_extern = false;
    let mut extern_align: u64 = 0;
    let mut i: usize = 0;
    while i < ds.len()
        invariant
            i <= ds@.len(),
            ds == &l.shared_regions,
            static_end as nat == placement::static_declared_bytes(ds@, i as nat),
            static_end <= l.static_smem_bytes as u64,
            seen_extern == (exists|k: int| 0 <= k < i && (#[trigger] ds@[k]).is_extern),
            extern_align as nat == placement::extern_align_of(ds@, i as nat),
            seen_extern ==> extern_align > 0,
            forall|k: int|
                0 <= k < i ==> {
                    let d = #[trigger] ds@[k];
                    &&& placement::align_valid(d.align_bytes)
                    &&& d.elem_bytes as nat == placement::elem_kind_bytes(d.elem_kind)
                    &&& if d.is_extern {
                        d.elem_kind == SharedElemKind::B8 && d.count <= l.dynamic_smem_bytes
                            && l.dynamic_smem_bytes > 0
                    } else {
                        d.count > 0
                    }
                    &&& kernel_symbol(d.name@) && d.name@ != l.entry_name@
                    &&& forall|p: int|
                        0 <= p < l.params@.len() ==> (#[trigger] l.params@[p]).name@ != d.name@
                },
            forall|a: int, b: int|
                #![trigger ds@[a], ds@[b]]
                0 <= a < b < i ==> {
                    &&& ds@[a].region_id != ds@[b].region_id
                    &&& ds@[a].name@ != ds@[b].name@
                    &&& !(ds@[a].is_extern && ds@[b].is_extern)
                },
        decreases ds.len() - i,
    {
        let d = &ds[i];
        if !align_is_valid(d.align_bytes) || d.elem_bytes != elem_kind_width(d.elem_kind) {
            return false;
        }
        if d.is_extern {
            if seen_extern || !matches!(d.elem_kind, SharedElemKind::B8) || d.count
                > l.dynamic_smem_bytes || l.dynamic_smem_bytes == 0 {
                return false;
            }
            seen_extern = true;
            extern_align = d.align_bytes as u64;
        } else {
            if d.count == 0 {
                return false;
            }
            let Some(aligned) = align_up_u64(static_end, d.align_bytes as u64) else {
                return false;
            };
            let Some(bytes) = (d.elem_bytes as u64).checked_mul(d.count as u64) else {
                return false;
            };
            let Some(next_end) = aligned.checked_add(bytes) else {
                return false;
            };
            if next_end > l.static_smem_bytes as u64 {
                return false;
            }
            static_end = next_end;
        }
        if !valid_symbol(&d.name) || same_bytes(&d.name, &l.entry_name) {
            return false;
        }
        let mut p: usize = 0;
        while p < l.params.len()
            invariant
                p <= l.params@.len(),
                forall|k: int| 0 <= k < p ==> (#[trigger] l.params@[k]).name@ != d.name@,
            decreases l.params.len() - p,
        {
            if same_bytes(&l.params[p].name, &d.name) {
                return false;
            }
            p += 1;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < ds@.len(),
                forall|k: int|
                    0 <= k < j ==> {
                        &&& (#[trigger] ds@[k]).region_id != d.region_id
                        &&& ds@[k].name@ != d.name@
                        &&& !(ds@[k].is_extern && d.is_extern)
                    },
            decreases i - j,
        {
            if ds[j].region_id == d.region_id || same_bytes(&ds[j].name, &d.name) || (
            ds[j].is_extern && d.is_extern) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    if static_end != l.static_smem_bytes as u64 {
        return false;
    }
    let total = if seen_extern {
        let Some(aligned) = align_up_u64(static_end, extern_align) else {
            return false;
        };
        let Some(tot) = aligned.checked_add(l.dynamic_smem_bytes as u64) else {
            return false;
        };
        tot
    } else {
        static_end
    };
    if total > l.max_smem_limit as u64 {
        return false;
    }
    proof {
        reveal(placement::general_shared);
        assert(placement::has_extern_region(ds@) == seen_extern);
        assert(placement::declared_total_bytes(l) == total as nat);
    }
    true
}

fn has_tensor_map_param(l: &CoreLaunch, target_map_id: u32) -> (ok: bool)
    ensures
        ok ==> exists|j: int|
            0 <= j < l.params@.len() && (#[trigger] l.params@[j]).kind == (
            CoreParamKind::TensorMap { map_id: target_map_id }),
{
    let mut j: usize = 0;
    while j < l.params.len()
        invariant
            j <= l.params@.len(),
        decreases l.params.len() - j,
    {
        if let CoreParamKind::TensorMap { map_id } = l.params[j].kind {
            if map_id == target_map_id {
                assert(l.params@[j as int].kind == (CoreParamKind::TensorMap {
                    map_id: target_map_id,
                }));
                return true;
            }
        }
        j += 1;
    }
    false
}

fn check_tensor_map_valid(s: &OpSpec, l: &CoreLaunch, idx: usize) -> (ok: bool)
    requires
        idx < l.tensor_maps@.len(),
    ensures
        ok ==> general::tensor_map_valid(s, l, idx as int),
{
    let m = &l.tensor_maps[idx];
    if (m.map_id as usize) != idx || (m.buf_id as usize) >= s.domain.buffers.len() {
        return false;
    }
    let b = &s.domain.buffers[m.buf_id as usize];
    if !elem_supported(b.dtype) {
        return false;
    }
    let rank = m.box_dims.len();
    if rank == 0 || rank > 5 || m.elem_strides.len() != rank || b.shape.len() != rank {
        return false;
    }
    let mut k: usize = 0;
    while k < rank
        invariant
            k <= rank == m.box_dims@.len() == m.elem_strides@.len(),
            forall|j: int|
                0 <= j < k ==> 1 <= #[trigger] m.box_dims@[j] <= 256 && 1 <= m.elem_strides@[j]
                    <= 8,
        decreases rank - k,
    {
        let bd = m.box_dims[k];
        let st = m.elem_strides[k];
        if bd == 0 || bd > 256 || st == 0 || st > 8 {
            return false;
        }
        k += 1;
    }
    // Compute tma_box_elements = size(tma_tile_shape(box_dims, elem_strides)) from tail to head.
    let ghost tile_sh = general::tma_tile_shape(m.box_dims@, m.elem_strides@);
    let mut elems: u64 = 1;
    let mut step: usize = rank;
    while step > 0
        invariant
            0 <= step <= rank == tile_sh.len() == m.box_dims@.len() == m.elem_strides@.len(),
            tile_sh == general::tma_tile_shape(m.box_dims@, m.elem_strides@),
            forall|j: int|
                0 <= j < rank ==> 1 <= #[trigger] m.box_dims@[j] <= 256 && 1 <= m.elem_strides@[j]
                    <= 8,
            elems as nat == size(tile_sh.skip(step as int)),
            elems <= 1_048_576,
        decreases step,
    {
        step -= 1;
        let d = rank - 1 - step;
        let bd = m.box_dims[d] as u64;
        let st = m.elem_strides[d] as u64;
        let cnt = (bd + st - 1) / st;
        let Some(next) = elems.checked_mul(cnt) else {
            return false;
        };
        if next > 1_048_576 {
            return false;
        }
        proof {
            let sub = tile_sh.skip(step as int);
            let k = step as int;
            assert(tile_sh.len() == rank);
            assert(0 <= k < m.box_dims@.len());
            assert(m.box_dims@.len() - 1 - k == d as int);
            assert(sub.len() == rank - step);
            assert(sub[0] == tile_sh[k]);
            assert(tile_sh[k] == general::tma_axis_count(
                m.box_dims@[m.box_dims@.len() - 1 - k],
                m.elem_strides@[m.box_dims@.len() - 1 - k],
            ) as int);
            assert(sub[0] == cnt as int);
            assert(sub.skip(1) =~= tile_sh.skip((step + 1) as int));
            assert(size(sub) == (cnt as nat) * size(tile_sh.skip((step + 1) as int)));
            assert(next as nat == (cnt as nat) * (elems as nat)) by (nonlinear_arith)
                requires
                    next == elems * cnt,
            ;
        }
        elems = next;
    }
    proof {
        assert(tile_sh.skip(0) =~= tile_sh);
    }
    let w = elem_width_u64(b.dtype);
    let Some(bytes) = elems.checked_mul(w) else {
        return false;
    };
    if bytes == 0 || bytes > 1_048_575 || bytes % 16 != 0 {
        return false;
    }
    let inner_cnt = ((m.box_dims[0] as u64) + (m.elem_strides[0] as u64) - 1) / (
    m.elem_strides[0] as u64);
    let inner_bytes = inner_cnt * w;
    proof {
        assert(general::tma_box_elements(m.box_dims@, m.elem_strides@) == elems as nat);
        assert(general::tma_box_bytes(b.dtype, m.box_dims@, m.elem_strides@) == bytes as nat);
        assert(general::tma_axis_count(m.box_dims@[0], m.elem_strides@[0]) == inner_cnt as nat);
        assert(inner_bytes as nat == general::tma_axis_count(m.box_dims@[0], m.elem_strides@[0])
            * element::width(b.dtype));
    }
    let swizzle_ok = match m.swizzle {
        SwizzleKind::Linear => true,
        SwizzleKind::Pad16B => false,
        SwizzleKind::Xor32B => inner_bytes == 32,
        SwizzleKind::Xor64B => inner_bytes == 64,
        SwizzleKind::Xor128B => inner_bytes == 128,
    };
    if !swizzle_ok {
        return false;
    }
    has_tensor_map_param(l, m.map_id)
}

/// Verify `general::parameters_valid(s, l)`.
pub fn check_parameters_valid(s: &OpSpec, l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> general::parameters_valid(s, l),
        ok ==> forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> element::supported(
                (#[trigger] s.domain.buffers@[b]).dtype,
            ),
{
    let caps = hw_profile(l.target_arch).caps;
    if !valid_symbol(&l.entry_name) || l.max_smem_limit > caps.max_smem_bytes {
        return false;
    }
    if s.domain.buffers.len() > l.params.len() {
        return false;
    }
    let mut area: u64 = 0;
    let mut i: usize = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len(),
            area as nat == general::param_area_bytes(l.params@.take(i as int)),
            area <= 32764,
            forall|k: int|
                0 <= k < i ==> {
                    let param = #[trigger] l.params@[k];
                    &&& param.param_id == k
                    &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
                    &&& match param.kind {
                        CoreParamKind::Ptr { buf_id } => k < s.domain.buffers@.len() && buf_id
                            == k as u32,
                        CoreParamKind::ScalarDim { dim_id } => general::scalar_dim_param_valid(
                            s,
                            dim_id,
                        ),
                        CoreParamKind::TensorMap { map_id } => map_id < l.tensor_maps@.len()
                            && l.tensor_maps@[map_id as int].map_id == map_id,
                        CoreParamKind::PeerPtrTable { .. } => false,
                    }
                },
            forall|a: int, b: int|
                0 <= a < b < i ==> (#[trigger] l.params@[a]).name@ != (
                #[trigger] l.params@[b]).name@,
        decreases l.params.len() - i,
    {
        let param = &l.params[i];
        if (param.param_id as usize) != i || !valid_symbol(&param.name) || same_bytes(
            &param.name,
            &l.entry_name,
        ) {
            return false;
        }
        let (align, sz): (u64, u64) = match param.kind {
            CoreParamKind::Ptr { buf_id } => {
                if i >= s.domain.buffers.len() || (buf_id as usize) != i {
                    return false;
                }
                (8, 8)
            },
            CoreParamKind::ScalarDim { dim_id } => {
                let valid = if !s.domain.dims.is_empty() {
                    (dim_id as usize) < s.domain.dims.len()
                } else {
                    (dim_id as usize) < s.domain.scalars.len()
                        && matches!(
                        s.domain.scalars[dim_id as usize].dtype,
                        Storage::U32
                    )
                };
                if !valid {
                    return false;
                }
                (4, 4)
            },
            CoreParamKind::TensorMap { map_id } => {
                if (map_id as usize) >= l.tensor_maps.len() || l.tensor_maps[map_id as usize].map_id
                    != map_id {
                    return false;
                }
                (64, 128)
            },
            CoreParamKind::PeerPtrTable { .. } => {
                return false;
            },
        };
        let Some(aligned) = align_up_u64(area, align) else {
            return false;
        };
        let Some(next_area) = aligned.checked_add(sz) else {
            return false;
        };
        if next_area > 32764 {
            return false;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < l.params@.len(),
                forall|k: int| 0 <= k < j ==> (#[trigger] l.params@[k]).name@ != param.name@,
            decreases i - j,
        {
            if same_bytes(&l.params[j].name, &param.name) {
                return false;
            }
            j += 1;
        }
        proof {
            let prefix = l.params@.take((i + 1) as int);
            assert(prefix.drop_last() =~= l.params@.take(i as int));
            assert(prefix.last() == l.params@[i as int]);
        }
        area = next_area;
        i += 1;
    }
    proof {
        assert(l.params@.take(l.params@.len() as int) =~= l.params@);
    }
    let mut b: usize = 0;
    while b < s.domain.buffers.len()
        invariant
            b <= s.domain.buffers@.len() <= l.params@.len(),
            forall|k: int|
                0 <= k < b ==> {
                    let param = #[trigger] l.params@[k];
                    &&& element::supported(s.domain.buffers@[k].dtype)
                    &&& param.kind == (CoreParamKind::Ptr { buf_id: k as u32 })
                },
        decreases s.domain.buffers.len() - b,
    {
        if !elem_supported(s.domain.buffers[b].dtype) {
            return false;
        }
        if !matches!(l.params[b].kind, CoreParamKind::Ptr { buf_id } if (buf_id as usize) == b) {
            return false;
        }
        b += 1;
    }
    assert forall|k: int| 0 <= k < s.domain.buffers@.len() implies element::supported(
        (#[trigger] s.domain.buffers@[k]).dtype,
    ) by {
        assert(l.params@[k].kind == (CoreParamKind::Ptr { buf_id: k as u32 }));
    }
    let mut tm: usize = 0;
    while tm < l.tensor_maps.len()
        invariant
            tm <= l.tensor_maps@.len(),
            forall|k: int| 0 <= k < tm ==> #[trigger] general::tensor_map_valid(s, l, k),
        decreases l.tensor_maps.len() - tm,
    {
        if !check_tensor_map_valid(s, l, tm) {
            return false;
        }
        tm += 1;
    }
    proof {
        reveal(general::parameters_valid);
    }
    true
}

fn inst_is_cta(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == cta_instruction(*inst),
{
    matches!(
        inst,
        KernelInst::BarSync
            | KernelInst::SmemBase { .. }
            | KernelInst::CvtRnBf16x2F32 { .. }
            | KernelInst::LdMatrixX4B16 { .. }
            | KernelInst::StMatrixX4B16 { .. }
            | KernelInst::MmaSyncBf16M16N8K16 { .. }
            | KernelInst::WgmmaFence
            | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
            | KernelInst::WgmmaMmaAsyncRsBf16 { .. }
            | KernelInst::WgmmaCommitGroup
            | KernelInst::WgmmaWaitGroup { .. }
            | KernelInst::FenceProxyAsyncSharedCta
    )
}

fn inst_is_async_tma(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == general::async_tma_opcode(*inst),
{
    match inst {
        KernelInst::LoadParamTensorMap { .. }
        | KernelInst::TmaLoadG2S { .. }
        | KernelInst::TmaStoreS2G { .. }
        | KernelInst::BulkCommitGroup
        | KernelInst::MbarrierInit { .. }
        | KernelInst::FenceMbarrierInitReleaseCluster
        | KernelInst::MbarrierArriveExpectTx { .. }
        | KernelInst::MbarrierArrive { .. }
        | KernelInst::MbarrierWaitParity { .. } => true,
        KernelInst::BulkWaitGroup { max_pending, .. } => *max_pending <= 7,
        KernelInst::SetMaxNReg { regs, .. } => 24 <= *regs && *regs <= 256 && *regs % 8 == 0,
        _ => false,
    }
}

fn inst_is_general_supported(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == general::spec_general_inst(*inst),
{
    let supported = match inst {
        KernelInst::LoadParamU64 { .. }
        | KernelInst::LoadParamU32 { .. }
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
        | KernelInst::SetpU32 { .. }
        | KernelInst::MulWideU32 { .. }
        | KernelInst::CvtU64U32 { .. }
        | KernelInst::OrB64Imm { .. }
        | KernelInst::AddU64 { .. }
        | KernelInst::AddU64Imm { .. }
        | KernelInst::AddRnF32 { .. }
        | KernelInst::SubRnF32 { .. }
        | KernelInst::MulRnF32 { .. }
        | KernelInst::FmaRnF32 { .. }
        | KernelInst::MaxF32 { .. }
        | KernelInst::SelpF32 { .. }
        | KernelInst::RcpApproxFtzF32 { .. }
        | KernelInst::LdGlobalF32 { .. }
        | KernelInst::LdGlobalBf16ToF32 { .. }
        | KernelInst::StGlobalF32 { .. }
        | KernelInst::StGlobalF32AsBf16 { .. }
        | KernelInst::RsqrtApproxFtzF32 { .. }
        | KernelInst::LdGlobalU32 { .. }
        | KernelInst::StGlobalU32 { .. }
        | KernelInst::LdGlobalU64 { .. }
        | KernelInst::LdAcquireSysGlobalU32 { .. }
        | KernelInst::StReleaseSysGlobalU32 { .. } => true,
        KernelInst::ShflSyncBflyF32 { offset, clamp, membermask, .. } => *offset < 32 && *clamp
            == 31 && *membermask == u32::MAX,
        KernelInst::Ex2ApproxF32 { ftz, .. } => *ftz,
        _ => inst_is_cta(inst) || inst_is_async_tma(inst),
    };
    if !supported {
        return false;
    }
    match inst {
        KernelInst::WgmmaWaitGroup { max_pending } => *max_pending <= WGMMA_MAX_PENDING,
        KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => wgmma_bf16_shape(
            *n_dim,
            d_regs.len(),
        ),
        _ => true,
    }
}

fn find_param_exact(l: &CoreLaunch, param_id: u32) -> (out: Option<&CoreParamDecl>)
    ensures
        match out {
            Some(d) => spec_find_param_decl(l, param_id) == Some(*d),
            None => spec_find_param_decl(l, param_id) is None,
        },
{
    let mut i: usize = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] l.params@[k]).param_id != param_id,
        decreases l.params.len() - i,
    {
        if l.params[i].param_id == param_id {
            proof {
                lemma_find_param_rec(l.params@, param_id, 0, i as int);
            }
            return Some(&l.params[i]);
        }
        i += 1;
    }
    proof {
        lemma_find_param_none(l.params@, param_id, 0);
    }
    None
}

proof fn lemma_find_param_rec(params: Seq<CoreParamDecl>, param_id: u32, start: int, hit: int)
    requires
        0 <= start <= hit < params.len(),
        forall|k: int| start <= k < hit ==> (#[trigger] params[k]).param_id != param_id,
        params[hit].param_id == param_id,
    ensures
        spec_find_param_rec(params, param_id, start) == Some(params[hit]),
    decreases hit - start,
{
    if start < hit {
        lemma_find_param_rec(params, param_id, start + 1, hit);
    }
}

proof fn lemma_find_param_none(params: Seq<CoreParamDecl>, param_id: u32, start: int)
    requires
        0 <= start <= params.len(),
        forall|k: int| start <= k < params.len() ==> (#[trigger] params[k]).param_id != param_id,
    ensures
        spec_find_param_rec(params, param_id, start) is None,
    decreases params.len() - start,
{
    if start < params.len() {
        lemma_find_param_none(params, param_id, start + 1);
    }
}

fn find_shared_exact(l: &CoreLaunch, region_id: u32) -> (found: bool)
    ensures
        found == (spec_find_shared_decl(l, region_id) is Some),
{
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            i <= l.shared_regions@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] l.shared_regions@[k]).region_id != region_id,
        decreases l.shared_regions.len() - i,
    {
        if l.shared_regions[i].region_id == region_id {
            proof {
                lemma_find_shared_rec(l.shared_regions@, region_id, 0, i as int);
            }
            return true;
        }
        i += 1;
    }
    proof {
        lemma_find_shared_none(l.shared_regions@, region_id, 0);
    }
    false
}

proof fn lemma_find_shared_rec(ds: Seq<CoreSharedDecl>, region_id: u32, start: int, hit: int)
    requires
        0 <= start <= hit < ds.len(),
        forall|k: int| start <= k < hit ==> (#[trigger] ds[k]).region_id != region_id,
        ds[hit].region_id == region_id,
    ensures
        spec_find_shared_rec(ds, region_id, start) == Some(ds[hit]),
    decreases hit - start,
{
    if start < hit {
        lemma_find_shared_rec(ds, region_id, start + 1, hit);
    }
}

proof fn lemma_find_shared_none(ds: Seq<CoreSharedDecl>, region_id: u32, start: int)
    requires
        0 <= start <= ds.len(),
        forall|k: int| start <= k < ds.len() ==> (#[trigger] ds[k]).region_id != region_id,
    ensures
        spec_find_shared_rec(ds, region_id, start) is None,
    decreases ds.len() - start,
{
    if start < ds.len() {
        lemma_find_shared_none(ds, region_id, start + 1);
    }
}

fn check_mbar_declared(l: &CoreLaunch, target: &MbarTarget) -> (ok: bool)
    ensures
        ok == general::mbar_target_declared(l, *target),
{
    match target {
        MbarTarget::StaticRegion { region_id } => find_shared_exact(l, *region_id),
        MbarTarget::AddrReg { .. } => true,
    }
}

fn check_tma_rank(l: &CoreLaunch, map_id: u32, rank: usize) -> (ok: bool)
    ensures
        ok == general::tma_rank_matches(l, map_id, rank as nat),
{
    if (map_id as usize) >= l.tensor_maps.len() {
        return false;
    }
    let m = &l.tensor_maps[map_id as usize];
    m.map_id == map_id && rank != 0 && rank <= 5 && m.box_dims.len() == rank && m.elem_strides.len()
        == rank
}

fn check_inst_launch_bound(l: &CoreLaunch, inst: &KernelInst) -> (ok: bool)
    ensures
        ok == general::inst_launch_bound(l, *inst),
{
    match inst {
        KernelInst::LoadParamU64 { param_id, .. } => match find_param_exact(l, *param_id) {
            Some(
                d,
            ) => matches!(
                d.kind,
                CoreParamKind::Ptr { .. } | CoreParamKind::PeerPtrTable { .. }
            ),
            None => false,
        },
        KernelInst::LoadParamU32 { param_id, .. } => match find_param_exact(l, *param_id) {
            Some(d) => matches!(d.kind, CoreParamKind::ScalarDim { .. }),
            None => false,
        },
        KernelInst::LoadParamTensorMap { param_id, .. } => match find_param_exact(l, *param_id) {
            Some(d) => match d.kind {
                CoreParamKind::TensorMap { map_id } => (map_id as usize) < l.tensor_maps.len()
                    && l.tensor_maps[map_id as usize].map_id == map_id,
                _ => false,
            },
            None => false,
        },
        KernelInst::SmemBase { region_id, .. } => find_shared_exact(l, *region_id),
        KernelInst::TmaLoadG2S { map_id, coords, mbar, .. } => check_tma_rank(
            l,
            *map_id,
            coords.len(),
        ) && check_mbar_declared(l, mbar),
        KernelInst::TmaStoreS2G { map_id, coords, .. } => check_tma_rank(l, *map_id, coords.len()),
        KernelInst::MbarrierInit { target, expected_arrivals } => *expected_arrivals > 0
            && *expected_arrivals <= 1_048_575 && check_mbar_declared(l, target),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => *tx_bytes <= 1_048_575
            && check_mbar_declared(l, target),
        KernelInst::MbarrierArrive { target } => check_mbar_declared(l, target),
        KernelInst::MbarrierWaitParity { target, parity, .. } => check_mbar_declared(l, target)
            && match parity {
            ParityOperand::Imm { val } => *val <= 1,
            ParityOperand::Reg { .. } => true,
        },
        KernelInst::BulkWaitGroup { max_pending, .. } => *max_pending <= 7,
        KernelInst::SetMaxNReg { regs, .. } => crate::profile::target_supports_setmaxnreg(
            l.target_arch,
        ) && 24 <= *regs && *regs <= 256 && *regs % 8 == 0,
        _ => true,
    }
}

fn scan_line_features(lines: &Vec<FlatPtxLine>) -> (res: (bool, bool))
    ensures
        res.0 == needs_cta(lines@),
        res.1 == general::has_tma_or_mbar_site(lines@),
{
    let mut has_cta = false;
    let mut has_async = false;
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            has_cta == exists|k: int|
                0 <= k < i && match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst } => cta_instruction(inst),
                    _ => false,
                },
            has_async == exists|k: int|
                0 <= k < i && match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst } => general::async_tma_opcode(inst),
                    _ => false,
                },
        decreases lines.len() - i,
    {
        if let FlatPtxLine::Inst { inst } = &lines[i] {
            if inst_is_cta(inst) {
                has_cta = true;
            }
            if inst_is_async_tma(inst) {
                has_async = true;
            }
        }
        i += 1;
    }
    (has_cta, has_async)
}

/// Verify `general::abi_valid(s, p, l)` given lowered lines `lines@ == kernel_lines(p)`.
pub(crate) fn check_abi_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
) -> (ok: bool)
    requires
        lines@ == kernel_lines(p),
    ensures
        ok ==> general::abi_valid(s, p, l),
        ok ==> general::parameters_valid(s, l),
        ok ==> forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> element::supported(
                (#[trigger] s.domain.buffers@[b]).dtype,
            ),
{
    if !check_parameters_valid(s, l) {
        return false;
    }
    let (has_cta, has_async) = scan_line_features(lines);
    if l.dynamic_smem_bytes > 0 && !has_cta {
        return false;
    }
    if has_cta || has_async {
        if !check_general_shared(l) {
            return false;
        }
    } else if l.static_smem_bytes != 0 || l.dynamic_smem_bytes != 0
        || !l.shared_regions.is_empty() {
        return false;
    }
    proof {
        reveal(general::abi_valid);
    }
    true
}

fn check_r_slice(regs: &Vec<Reg32>, p: &KernelProgram) -> (ok: bool)
    ensures
        ok == spec_r_slice_ok(regs@, p),
{
    let mut i: usize = 0;
    while i < regs.len()
        invariant
            i <= regs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] regs@[k]).id < p.reg_r_count,
        decreases regs.len() - i,
    {
        if regs[i].id >= p.reg_r_count {
            return false;
        }
        i += 1;
    }
    true
}

fn check_f_slice(regs: &Vec<RegF32>, p: &KernelProgram) -> (ok: bool)
    ensures
        ok == spec_f_slice_ok(regs@, p),
{
    let mut i: usize = 0;
    while i < regs.len()
        invariant
            i <= regs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] regs@[k]).id < p.reg_f_count,
        decreases regs.len() - i,
    {
        if regs[i].id >= p.reg_f_count {
            return false;
        }
        i += 1;
    }
    true
}

fn check_loop_registers_rec(body: &[KernelStmt], p: &KernelProgram) -> (ok: bool)
    ensures
        ok == loop_registers_valid(body@, p),
    decreases body@,
{
    if body.is_empty() {
        return true;
    }
    let head_ok = match &body[0] {
        KernelStmt::Inst { .. } => true,
        KernelStmt::If { then_body, else_body, .. } => check_loop_registers_rec(
            then_body.as_slice(),
            p,
        ) && check_loop_registers_rec(else_body.as_slice(), p),
        KernelStmt::WhileLtU32 { loop_state_u32, loop_state_f32, body: inner, .. } => check_r_slice(
            loop_state_u32,
            p,
        ) && check_f_slice(loop_state_f32, p) && check_loop_registers_rec(inner.as_slice(), p),
    };
    if !head_ok {
        return false;
    }
    let tail = &body[1..];
    proof {
        assert(tail@ =~= body@.skip(1));
    }
    check_loop_registers_rec(tail, p)
}

fn count_label_need_rec(body: &[KernelStmt]) -> (out: Option<u32>)
    ensures
        out is Some ==> out->Some_0 as nat == spec_label_need(body@),
    decreases body@,
{
    if body.is_empty() {
        return Some(0);
    }
    let head: u32 = match &body[0] {
        KernelStmt::Inst { inst, .. } => match inst {
            KernelInst::MbarrierWaitParity { .. } => 1,
            _ => 0,
        },
        KernelStmt::If { then_body, else_body, .. } => {
            let extra: u32 = if else_body.is_empty() {
                1
            } else {
                2
            };
            let t = count_label_need_rec(then_body.as_slice())?;
            let e = count_label_need_rec(else_body.as_slice())?;
            extra.checked_add(t)?.checked_add(e)?
        },
        KernelStmt::WhileLtU32 { body: inner, .. } => {
            let b = count_label_need_rec(inner.as_slice())?;
            2u32.checked_add(b)?
        },
    };
    let tail = &body[1..];
    proof {
        assert(tail@ =~= body@.skip(1));
    }
    let rest = count_label_need_rec(tail)?;
    head.checked_add(rest)
}

/// Verify `general::program_valid(p, l)` and `general::block_register_budget(p, l)`.
pub(crate) fn check_program_valid(
    p: &KernelProgram,
    l: &CoreLaunch,
    module: &VerifiedPtxModule,
) -> (ok: bool)
    requires
        spec_ast_refines_program(*l, *p, *module),
        module.lines@ == kernel_lines(p),
    ensures
        ok ==> general::program_valid(p, l) && general::block_register_budget(p, l),
{
    if validate_program_regs_and_arch(p, l).is_err() {
        return false;
    }
    let (has_cta, has_async) = scan_line_features(&module.lines);
    let b0 = l.block[0] as u64;
    let b1 = l.block[1] as u64;
    let b2 = l.block[2] as u64;
    let Some(b01) = b0.checked_mul(b1) else {
        return false;
    };
    let Some(bthreads) = b01.checked_mul(b2) else {
        return false;
    };
    let caps = hw_profile(l.target_arch).caps;
    if bthreads == 0 || bthreads > caps.max_threads_per_cta as u64 {
        return false;
    }
    if (l.static_smem_bytes as u64) + (l.dynamic_smem_bytes as u64) > caps.max_smem_bytes as u64 {
        return false;
    }
    if (has_cta || has_async) && bthreads % 32 != 0 {
        return false;
    }
    let words: u64 = (p.reg_p_count as u64) + (p.reg_h_count as u64) + (p.reg_r_count as u64) + 2
        * (p.reg_rd_count as u64) + (p.reg_f_count as u64);
    let has_smnr = has_async && scan_has_setmaxnreg(&module.lines);
    if has_smnr {
        if words > 512 || bthreads % 128 != 0 {
            return false;
        }
        let Some(limit) = l.maxnreg else {
            return false;
        };
        if limit < 24 || limit > caps.max_regs_per_thread || limit % 8 != 0 {
            return false;
        }
        let Some(base_cta_regs) = bthreads.checked_mul(limit as u64) else {
            return false;
        };
        if base_cta_regs > caps.max_regs_per_cta as u64 {
            return false;
        }
        proof {
            reveal(general::spec_setmaxnreg_block_budget);
            reveal(general::spec_setmaxnreg_program_valid);
            assert((limit as nat) * (bthreads as nat) == (bthreads as nat) * (limit as nat))
                by (nonlinear_arith);
        }
    } else {
        if words > caps.max_regs_per_thread as u64 || words > caps.max_regs_per_cta as u64 {
            return false;
        }
        if let Some(limit) = l.maxnreg {
            if limit < 24 || limit > caps.max_regs_per_thread || limit % 8 != 0 || words
                > limit as u64 {
                return false;
            }
        }
        let Some(cta_regs) = words.checked_mul(bthreads) else {
            return false;
        };
        if cta_regs > caps.max_regs_per_cta as u64 {
            return false;
        }
    }
    if !check_loop_registers_rec(p.body.as_slice(), p) {
        return false;
    }
    let Some(need) = count_label_need_rec(p.body.as_slice()) else {
        return false;
    };
    if need == u32::MAX {
        return false;
    }
    let mut i: usize = 0;
    while i < module.lines.len()
        invariant
            i <= module.lines@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] module.lines@[k] {
                    FlatPtxLine::Inst { inst } => general::spec_general_inst(inst)
                        && general::inst_launch_bound(l, inst),
                    _ => true,
                },
        decreases module.lines.len() - i,
    {
        if let FlatPtxLine::Inst { inst } = &module.lines[i] {
            if !inst_is_general_supported(inst) || !check_inst_launch_bound(l, inst) {
                return false;
            }
        }
        i += 1;
    }
    proof {
        lemma_ast_refines_labels_unique_and_scoped(*l, *p, *module);
        assert(bthreads as nat == general::block_threads(l));
        assert(words as nat == virtual_register_words(p));
    }
    true
}

pub open spec fn env_matches_dims(dims: Seq<DimBound>, env: spec_fn(u32) -> int) -> bool {
    forall|id: u32|
        (id as int) < dims.len() ==> dims[id as int].min <= #[trigger] env(id)
            <= dims[id as int].max && env(id) % (dims[id as int].multiple_of as int) == 0
}

fn eval_dim_expr_bounds(dims: &Vec<DimBound>, e: DimExpr) -> (out: Option<(u64, u64)>)
    requires
        dims@.len() <= u32::MAX,
        forall|i: int|
            0 <= i < dims@.len() ==> (#[trigger] dims@[i]).multiple_of > 0 && dims@[i].min
                <= dims@[i].max <= u32::MAX,
    ensures
        out is Some ==> {
            let (lo, hi) = out->Some_0;
            &&& match e {
                DimExpr::Const { .. } => true,
                DimExpr::Dim { dim_id } => dim_id < dims@.len(),
                DimExpr::DivConst { dim_id, divisor } | DimExpr::CdivConst { dim_id, divisor } => {
                    dim_id < dims@.len() && divisor > 0
                },
            }
            &&& lo <= hi
            &&& forall|env: spec_fn(u32) -> int|
                env_matches_dims(dims@, env) ==> lo as int <= #[trigger] spec_eval_dim_expr(e, env)
                    <= hi as int
        },
{
    match e {
        DimExpr::Const { val } => Some((val, val)),
        DimExpr::Dim { dim_id } => {
            if (dim_id as usize) >= dims.len() {
                return None;
            }
            let d = dims[dim_id as usize];
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies d.min as int
                    <= #[trigger] spec_eval_dim_expr(e, env) <= d.max as int by {
                    let v = env(dim_id);
                    assert(d.min as int <= v <= d.max as int);
                }
            }
            Some((d.min, d.max))
        },
        DimExpr::DivConst { dim_id, divisor } => {
            if (dim_id as usize) >= dims.len() || divisor == 0 {
                return None;
            }
            let d = dims[dim_id as usize];
            let lo = d.min / divisor;
            let hi = d.max / divisor;
            proof {
                lemma_div_is_ordered(d.min as int, d.max as int, divisor as int);
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies lo as int <= #[trigger] spec_eval_dim_expr(
                    e,
                    env,
                ) <= hi as int by {
                    let v = env(dim_id);
                    assert(d.min as int <= v <= d.max as int);
                    lemma_div_is_ordered(d.min as int, v, divisor as int);
                    lemma_div_is_ordered(v, d.max as int, divisor as int);
                }
            }
            Some((lo, hi))
        },
        DimExpr::CdivConst { dim_id, divisor } => {
            if (dim_id as usize) >= dims.len() || divisor == 0 {
                return None;
            }
            let d = dims[dim_id as usize];
            let lo_num = d.min.checked_add(divisor - 1)?;
            let hi_num = d.max.checked_add(divisor - 1)?;
            let lo = lo_num / divisor;
            let hi = hi_num / divisor;
            proof {
                lemma_div_is_ordered(lo_num as int, hi_num as int, divisor as int);
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies lo as int <= #[trigger] spec_eval_dim_expr(
                    e,
                    env,
                ) <= hi as int by {
                    let v = env(dim_id);
                    assert(d.min as int <= v <= d.max as int);
                    lemma_div_is_ordered(lo_num as int, v + (divisor as int) - 1, divisor as int);
                    lemma_div_is_ordered(v + (divisor as int) - 1, hi_num as int, divisor as int);
                }
            }
            Some((lo, hi))
        },
    }
}

/// Verify `forall|inp| input_valid(s, &inp) ==> general::grid_geometry(s, l, &inp)`.
pub fn check_grid_geometry(s: &OpSpec, l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> general::grid_geometry(s, l, &inp),
{
    if s.domain.dims.len() > u32::MAX as usize {
        return false;
    }
    let mut i: usize = 0;
    while i < s.domain.dims.len()
        invariant
            i <= s.domain.dims@.len() <= u32::MAX,
            forall|k: int|
                0 <= k < i ==> (#[trigger] s.domain.dims@[k]).multiple_of > 0
                    && s.domain.dims@[k].min <= s.domain.dims@[k].max <= u32::MAX,
        decreases s.domain.dims.len() - i,
    {
        let d = s.domain.dims[i];
        if d.multiple_of == 0 || d.min > d.max || d.max > u32::MAX as u64 {
            return false;
        }
        i += 1;
    }
    let Some((gx_lo, gx_hi)) = eval_dim_expr_bounds(&s.domain.dims, l.grid[0]) else {
        return false;
    };
    let Some((gy_lo, gy_hi)) = eval_dim_expr_bounds(&s.domain.dims, l.grid[1]) else {
        return false;
    };
    let Some((gz_lo, gz_hi)) = eval_dim_expr_bounds(&s.domain.dims, l.grid[2]) else {
        return false;
    };
    if gx_lo < 1 || gx_hi > 2_147_483_647 || gy_lo < 1 || gy_hi > 65_535 || gz_lo < 1 || gz_hi
        > 65_535 {
        return false;
    }
    let bx = l.block[0] as u64;
    let by = l.block[1] as u64;
    let bz = l.block[2] as u64;
    if bx == 0 || bx > 1024 || by == 0 || by > 1024 || bz == 0 || bz > 64 {
        return false;
    }
    let Some(bxy) = bx.checked_mul(by) else {
        return false;
    };
    let Some(bthreads) = bxy.checked_mul(bz) else {
        return false;
    };
    let caps = hw_profile(l.target_arch).caps;
    if bthreads > caps.max_threads_per_cta as u64 {
        return false;
    }
    proof {
        assert forall|inp: InputState| #[trigger]
            input_valid(s, &inp) implies general::grid_geometry(s, l, &inp) by {
            reveal(general::grid_geometry);
            assert(env_matches_dims(s.domain.dims@, inp.dims)) by {
                assert(domain_assumptions(s, &inp));
                assert forall|id: u32|
                    (id as int) < s.domain.dims@.len() implies s.domain.dims@[id as int].min
                    <= #[trigger] (inp.dims)(id) <= s.domain.dims@[id as int].max && (inp.dims)(id)
                    % (s.domain.dims@[id as int].multiple_of as int) == 0 by {
                    let i = id as int;
                    let d = s.domain.dims@[i];
                    assert((i as u32) == id);
                    assert(d.min <= (inp.dims)(i as u32) <= d.max);
                }
            }
            assert(general::dim_expr_valid(s, l.grid[0]));
            assert(general::dim_expr_valid(s, l.grid[1]));
            assert(general::dim_expr_valid(s, l.grid[2]));
            assert(gx_lo as int <= spec_eval_dim_expr(l.grid[0], inp.dims) <= gx_hi as int);
            assert(gy_lo as int <= spec_eval_dim_expr(l.grid[1], inp.dims) <= gy_hi as int);
            assert(gz_lo as int <= spec_eval_dim_expr(l.grid[2], inp.dims) <= gz_hi as int);
            assert(bthreads >= 1) by (nonlinear_arith)
                requires
                    bx >= 1 && by >= 1 && bz >= 1,
                    bxy == bx * by,
                    bthreads == bxy * bz,
            ;
            assert(general::block_threads(l) == bthreads as nat);
        }
    }
    true
}

fn eval_extent_max(dims: &Vec<DimBound>, e: &Extent) -> (out: Option<u64>)
    requires
        dims@.len() <= u32::MAX,
        forall|i: int|
            0 <= i < dims@.len() ==> (#[trigger] dims@[i]).multiple_of > 0 && dims@[i].min
                <= dims@[i].max <= u32::MAX,
    ensures
        out is Some ==> forall|env: spec_fn(u32) -> int|
            env_matches_dims(dims@, env) ==> #[trigger] extent(*e, env) <= out->Some_0 as int,
    decreases e,
{
    match e {
        Extent::Const { val } => Some(*val),
        Extent::Dim { dim_id } => {
            if (*dim_id as usize) >= dims.len() {
                return None;
            }
            let hi = dims[*dim_id as usize].max;
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies #[trigger] extent(*e, env)
                    <= hi as int by {
                    let v = env(*dim_id);
                    assert(v <= hi as int);
                }
            }
            Some(hi)
        },
        Extent::Div { dim_id, divisor } => {
            if (*dim_id as usize) >= dims.len() || *divisor == 0 {
                return None;
            }
            let hi = dims[*dim_id as usize].max / *divisor;
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies #[trigger] extent(*e, env)
                    <= hi as int by {
                    let v = env(*dim_id);
                    if v >= 0 && v % (*divisor as int) == 0 {
                        lemma_div_is_ordered(v, dims@[*dim_id as int].max as int, *divisor as int);
                    }
                }
            }
            Some(hi)
        },
        Extent::Cdiv { dim_id, divisor } => {
            if (*dim_id as usize) >= dims.len() || *divisor == 0 {
                return None;
            }
            let num = dims[*dim_id as usize].max.checked_add(*divisor - 1)?;
            let hi = num / *divisor;
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies #[trigger] extent(*e, env)
                    <= hi as int by {
                    let v = env(*dim_id);
                    if v >= 0 {
                        lemma_div_is_ordered(
                            v + (*divisor as int) - 1,
                            num as int,
                            *divisor as int,
                        );
                    }
                }
            }
            Some(hi)
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return None;
            }
            let inner_hi = eval_extent_max(dims, inner)?;
            let num = inner_hi.checked_add(*divisor - 1)?;
            let hi = num / *divisor;
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies #[trigger] extent(*e, env)
                    <= hi as int by {
                    let v = extent(**inner, env);
                    if v >= 0 {
                        lemma_div_is_ordered(
                            v + (*divisor as int) - 1,
                            num as int,
                            *divisor as int,
                        );
                    }
                }
            }
            Some(hi)
        },
        Extent::Add(a, b) => {
            let ha = eval_extent_max(dims, a)?;
            let hb = eval_extent_max(dims, b)?;
            let sum = ha.checked_add(hb)?;
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies #[trigger] extent(*e, env)
                    <= sum as int by {
                    let x = extent(**a, env);
                    let y = extent(**b, env);
                    assert(x <= ha as int && y <= hb as int);
                }
            }
            Some(sum)
        },
        Extent::Mul(a, b) => {
            let ha = eval_extent_max(dims, a)?;
            let hb = eval_extent_max(dims, b)?;
            let prod = ha.checked_mul(hb)?;
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    env_matches_dims(dims@, env) implies #[trigger] extent(*e, env)
                    <= prod as int by {
                    let x = extent(**a, env);
                    let y = extent(**b, env);
                    if x >= 0 && y >= 0 {
                        assert(x * y <= (ha as int) * (hb as int)) by (nonlinear_arith)
                            requires
                                0 <= x <= ha as int,
                                0 <= y <= hb as int,
                        ;
                    }
                }
            }
            Some(prod)
        },
    }
}

proof fn lemma_offset_bounds_and_coord(sh: Shape, p: Shape)
    requires
        positive(sh),
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh),
        coord(sh, offset(sh, p)) =~= p,
    decreases sh.len(),
{
    if sh.len() > 0 {
        let tail = sh.skip(1);
        let ptail = p.skip(1);
        assert(positive(tail));
        assert(inside(tail, ptail));
        lemma_offset_bounds_and_coord(tail, ptail);
        let s_tail = size(tail) as int;
        let off_tail = offset(tail, ptail);
        assert(s_tail >= 1) by {
            lemma_size_positive(tail);
        }
        let off = p[0] * s_tail + off_tail;
        assert(0 <= off && off < sh[0] * s_tail) by (nonlinear_arith)
            requires
                0 <= p[0] < sh[0],
                s_tail >= 1,
                0 <= off_tail < s_tail,
                off == p[0] * s_tail + off_tail,
        ;
        lemma_fundamental_div_mod_converse(off, s_tail, p[0], off_tail);
        lemma_small_mod(p[0] as nat, sh[0] as nat);
        assert forall|j: int| 0 <= j < sh.len() implies #[trigger] coord(sh, off)[j] == p[j] by {
            if j == 0 {
                assert(sh.skip(1) =~= tail);
                assert((off / s_tail) % sh[0] == p[0]);
            } else {
                let s_j = size(sh.skip(j + 1)) as int;
                assert(tail.skip(j) =~= sh.skip(j + 1));
                lemma_size_divides_prefix(tail, j - 1);
                let q = s_tail / s_j;
                assert(s_j >= 1) by {
                    lemma_size_positive(sh.skip(j + 1));
                }
                assert(s_tail == q * s_j && q % sh[j] == 0) by {
                    lemma_size_multiple_axis(tail, j - 1);
                }
                assert(off == (p[0] * q) * s_j + off_tail) by (nonlinear_arith)
                    requires
                        off == p[0] * s_tail + off_tail,
                        s_tail == q * s_j,
                ;
                lemma_fundamental_div_mod(off_tail, s_j);
                lemma_mod_bound(off_tail, s_j);
                assert(off == (p[0] * q + off_tail / s_j) * s_j + off_tail % s_j)
                    by (nonlinear_arith)
                    requires
                        off == (p[0] * q) * s_j + off_tail,
                        off_tail == s_j * (off_tail / s_j) + off_tail % s_j,
                ;
                lemma_fundamental_div_mod_converse(
                    off,
                    s_j,
                    p[0] * q + off_tail / s_j,
                    off_tail % s_j,
                );
                assert(off / s_j == p[0] * q + off_tail / s_j);
                let r_q = q / sh[j];
                lemma_fundamental_div_mod(q, sh[j]);
                assert(p[0] * q == sh[j] * (p[0] * r_q)) by (nonlinear_arith)
                    requires
                        q == sh[j] * r_q,
                ;
                lemma_mod_multiples_vanish(p[0] * r_q, off_tail / s_j, sh[j]);
                assert((off / s_j) % sh[j] == (off_tail / s_j) % sh[j]);
                assert(tail[j - 1] == sh[j] && ptail[j - 1] == p[j]);
                assert(coord(tail, off_tail)[j - 1] == ptail[j - 1]);
                assert(coord(tail, off_tail)[j - 1] == (off_tail / s_j) % sh[j]);
            }
        }
    }
}

proof fn lemma_size_positive(sh: Shape)
    requires
        positive(sh),
    ensures
        size(sh) >= 1,
    decreases sh.len(),
{
    if sh.len() > 0 {
        lemma_size_positive(sh.skip(1));
        assert(sh[0] >= 1);
        lemma_mul_inequality(1, sh[0], size(sh.skip(1)) as int);
    }
}

proof fn lemma_size_divides_prefix(sh: Shape, j: int)
    requires
        positive(sh),
        0 <= j < sh.len(),
    ensures
        size(sh.skip(j + 1)) >= 1,
        (size(sh) as int) % (size(sh.skip(j + 1)) as int) == 0,
    decreases j,
{
    lemma_size_positive(sh.skip(j + 1));
    if j == 0 {
        lemma_mod_multiples_basic(sh[0], size(sh.skip(1)) as int);
    } else {
        assert(sh.skip(1).skip(j) =~= sh.skip(j + 1));
        lemma_size_divides_prefix(sh.skip(1), j - 1);
        let d = size(sh.skip(j + 1)) as int;
        let q = (size(sh.skip(1)) as int) / d;
        lemma_fundamental_div_mod(size(sh.skip(1)) as int, d);
        assert((size(sh) as int) == (sh[0] * q) * d) by (nonlinear_arith)
            requires
                size(sh) as int == sh[0] * (size(sh.skip(1)) as int),
                size(sh.skip(1)) as int == d * q,
        ;
        lemma_mod_multiples_basic(sh[0] * q, d);
    }
}

proof fn lemma_size_multiple_axis(sh: Shape, j: int)
    requires
        positive(sh),
        0 <= j < sh.len(),
    ensures
        size(sh.skip(j + 1)) >= 1,
        (size(sh) as int) == ((size(sh) as int) / (size(sh.skip(j + 1)) as int)) * (size(
            sh.skip(j + 1),
        ) as int),
        (((size(sh) as int) / (size(sh.skip(j + 1)) as int)) % sh[j]) == 0,
    decreases j,
{
    lemma_size_divides_prefix(sh, j);
    let d = size(sh.skip(j + 1)) as int;
    lemma_fundamental_div_mod(size(sh) as int, d);
    if j == 0 {
        lemma_div_by_multiple(sh[0], d);
        assert((size(sh) as int) / d == sh[0]);
        lemma_mod_self_0(sh[0]);
    } else {
        assert(sh.skip(1).skip(j) =~= sh.skip(j + 1));
        lemma_size_multiple_axis(sh.skip(1), j - 1);
        let q1 = (size(sh.skip(1)) as int) / d;
        assert(size(sh) as int == (sh[0] * q1) * d) by (nonlinear_arith)
            requires
                size(sh) as int == sh[0] * (size(sh.skip(1)) as int),
                size(sh.skip(1)) as int == q1 * d,
        ;
        lemma_div_by_multiple(sh[0] * q1, d);
        let r1 = q1 / sh[j];
        lemma_fundamental_div_mod(q1, sh[j]);
        assert(sh[0] * q1 == (sh[0] * r1) * sh[j]) by (nonlinear_arith)
            requires
                q1 == sh[j] * r1,
        ;
        lemma_mod_multiples_basic(sh[0] * r1, sh[j]);
    }
}

spec fn general_supplies_byte(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    b: u32,
    a: int,
) -> bool {
    &&& b < s.domain.buffers@.len()
    &&& readable_buffer(s, b as int)
    &&& ctx.params_u64[b] as int <= a < general::buffer_end(s, inp, ctx, b)
}

spec fn general_input_byte(s: &OpSpec, inp: &InputState, ctx: ThreadContext, a: int) -> int {
    let b = choose|b: u32| general_supplies_byte(s, inp, ctx, b, a);
    let off = a - ctx.params_u64[b] as int;
    let d = buffer_dtype_at(s, b as int);
    let w = element::width(d) as int;
    let sh = buffer_shape(s, inp, b as int);
    let word = old_bits(inp, b as int, coord(sh, off / w));
    element::bytes(d, word)[off % w]
}

proof fn lemma_load_from_bytes(d: Storage, mem: Map<int, int>, a: int, word: int)
    requires
        element::transferable(d),
        d.finite(word),
        forall|k: int|
            0 <= k < element::width(d) ==> #[trigger] mem.dom().contains(a + k) && mem[a + k]
                == element::bytes(d, word)[k],
    ensures
        spec_bytes_initialized(mem, a, element::width(d)),
        element::load(d, mem, a) == word,
{
    reveal(vstd::arithmetic::power::pow);
    if d is Bf16 {
        assert(Storage::Bf16.bits() == 16 && pow2(16) == 65536) by (compute_only);
        assert(0 <= word < 65536);
        assert(element::width(d) == 2);
        assert(mem.dom().contains(a + 0) && mem.dom().contains(a + 1));
        assert(spec_bytes_initialized(mem, a + 2, 0));
        assert(spec_bytes_initialized(mem, a + 1, 1));
        assert(spec_bytes_initialized(mem, a, 2));
        let b0 = word % 256;
        let b1 = (word / 256) % 256;
        assert(mem[a] == b0 && mem[a + 1] == b1);
        assert(word == b0 + 256 * b1) by (nonlinear_arith)
            requires
                0 <= word < 65536,
                b0 == word % 256,
                b1 == (word / 256) % 256,
        ;
    } else {
        assert(d.bits() == 32);
        assert(pow2(32) == 4294967296) by (compute_only);
        assert(0 <= word < 4294967296);
        assert(element::width(d) == 4);
        assert(mem.dom().contains(a + 0) && mem.dom().contains(a + 1) && mem.dom().contains(a + 2)
            && mem.dom().contains(a + 3));
        assert(spec_bytes_initialized(mem, a + 4, 0));
        assert(spec_bytes_initialized(mem, a + 3, 1));
        assert(spec_bytes_initialized(mem, a + 2, 2));
        assert(spec_bytes_initialized(mem, a + 1, 3));
        assert(spec_bytes_initialized(mem, a, 4));
        let b0 = word % 256;
        let b1 = (word / 256) % 256;
        let b2 = (word / 65536) % 256;
        let b3 = (word / 16777216) % 256;
        assert(mem[a] == b0 && mem[a + 1] == b1 && mem[a + 2] == b2 && mem[a + 3] == b3);
        assert(word == b0 + 256 * b1 + 65536 * b2 + 16777216 * b3) by (nonlinear_arith)
            requires
                0 <= word < 4294967296,
                b0 == word % 256,
                b1 == (word / 256) % 256,
                b2 == (word / 65536) % 256,
                b3 == (word / 16777216) % 256,
        ;
    }
}

proof fn lemma_param_area_ge_len(params: Seq<CoreParamDecl>)
    ensures
        4 * params.len() <= general::param_area_bytes(params),
    decreases params.len(),
{
    if params.len() > 0 {
        let prev = general::param_area_bytes(params.drop_last());
        let last = params.last();
        lemma_param_area_ge_len(params.drop_last());
        let align = general::param_align(last.kind);
        assert(align >= 4);
        let q = ((prev + align - 1) as int) / (align as int);
        lemma_fundamental_div_mod((prev + align - 1) as int, align as int);
        lemma_mod_bound((prev + align - 1) as int, align as int);
        assert(placement::align_up(prev, align) >= prev);
        assert(general::param_size(last.kind) >= 4);
    }
}

proof fn lemma_general_input_mem(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
) -> (mem: Map<int, int>)
    requires
        input_valid(s, inp),
        forall|b: u32|
            b < s.domain.buffers@.len() ==> #[trigger] general::buffer_interval(s, l, inp, ctx, b),
        forall|a: u32, b: u32|
            #![trigger ctx.params_u64[a], ctx.params_u64[b]]
            a < s.domain.buffers@.len() && b < s.domain.buffers@.len() && a != b
                ==> general::buffer_end(s, inp, ctx, a) <= ctx.params_u64[b] as int
                || general::buffer_end(s, inp, ctx, b) <= ctx.params_u64[a] as int,
    ensures
        spec_mem_well_formed(mem),
        forall|b: u32, p: Shape| #[trigger]
            general::cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
                let d = buffer_dtype_at(s, b as int);
                let a = general::cell_address(s, inp, ctx, b, p);
                &&& spec_bytes_initialized(mem, a, element::width(d))
                &&& element::load(d, mem, a) == old_bits(inp, b as int, p)
            },
{
    hide(well_formed);
    hide(constraints_hold);
    hide(buffer_shape);
    hide(element::load);
    lemma_int_range(0, 18446744073709551616);
    let mem = Map::new(
        set_int_range(0, 18446744073709551616).filter(
            |a: int| exists|b: u32| general_supplies_byte(s, inp, ctx, b, a),
        ),
        |a: int| general_input_byte(s, inp, ctx, a),
    );
    assert forall|a: int| #[trigger] mem.dom().contains(a) implies 0 <= a < 18446744073709551616
        && 0 <= mem[a] < 256 by {
        let b = choose|b: u32| general_supplies_byte(s, inp, ctx, b, a);
        assert(general::buffer_interval(s, l, inp, ctx, b));
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d) as int;
        let off = a - ctx.params_u64[b] as int;
        let byte = off % w;
        assert(0 <= byte < w <= 4);
        assert(byte == 0 || byte == 1 || byte == 2 || byte == 3);
    }
    assert forall|b: u32, p: Shape| #[trigger]
        general::cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let d = buffer_dtype_at(s, b as int);
        let a = general::cell_address(s, inp, ctx, b, p);
        &&& spec_bytes_initialized(mem, a, element::width(d))
        &&& element::load(d, mem, a) == old_bits(inp, b as int, p)
    } by {
        assert(general::buffer_interval(s, l, inp, ctx, b));
        assert(buffer_input_ok(s, inp, b as int));
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d) as int;
        let sh = buffer_shape(s, inp, b as int);
        let base_a = ctx.params_u64[b] as int;
        let idx = offset(sh, p);
        lemma_offset_bounds_and_coord(sh, p);
        let a = general::cell_address(s, inp, ctx, b, p);
        assert(idx * w == w * idx) by (nonlinear_arith);
        assert(a == base_a + idx * w);
        let word = old_bits(inp, b as int, p);
        assert(word == ((inp.tensors)(b).at)(p));
        assert(d.finite(word));
        assert forall|k: int| 0 <= k < w implies #[trigger] mem.dom().contains(a + k) && mem[a + k]
            == element::bytes(d, word)[k] by {
            let x = a + k;
            assert(base_a <= x && x < general::buffer_end(s, inp, ctx, b)) by (nonlinear_arith)
                requires
                    0 <= idx < size(sh) as int,
                    0 <= k < w,
                    w == 2 || w == 4,
                    a == base_a + idx * w,
                    x == a + k,
                    general::buffer_end(s, inp, ctx, b) == base_a + (size(sh) as int) * w,
            ;
            assert(general_supplies_byte(s, inp, ctx, b, x));
            let c = choose|c: u32| general_supplies_byte(s, inp, ctx, c, x);
            if c != b {
                assert(general::buffer_end(s, inp, ctx, b) <= ctx.params_u64[c] as int
                    || general::buffer_end(s, inp, ctx, c) <= ctx.params_u64[b] as int);
                assert(false);
            }
            assert(c == b);
            lemma_fundamental_div_mod_converse(idx * w + k, w, idx, k);
            assert((x - base_a) / w == idx && (x - base_a) % w == k);
            assert(coord(sh, idx) =~= p);
        }
        reveal(element::load);
        lemma_load_from_bytes(d, mem, a, word);
    }
    mem
}

proof fn lemma_construct_general_binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    bases: Seq<u64>,
    caps: Seq<u64>,
)
    requires
        input_valid(s, inp),
        general::parameters_valid(s, l),
        forall|i: int|
            0 <= i < s.domain.dims@.len() ==> (#[trigger] s.domain.dims@[i]).max <= u32::MAX,
        bases.len() == s.domain.buffers@.len(),
        caps.len() == s.domain.buffers@.len(),
        forall|b: int|
            0 <= b < bases.len() ==> {
                let d = buffer_dtype_at(s, b);
                let sh = buffer_shape(s, inp, b);
                &&& (#[trigger] bases[b]) % 16 == 0
                &&& (size(sh) as int) * (element::width(d) as int) <= caps[b] as int
                &&& (bases[b] as int) + (caps[b] as int) <= 18446744073709551616
            },
        forall|a: int, b: int|
            0 <= a < b < bases.len() ==> (bases[a] as int) + (caps[a] as int) <= bases[b] as int,
    ensures
        exists|base: ThreadContext, mem: Map<int, int>| general::binding(s, l, inp, base, mem),
{
    hide(well_formed);
    hide(constraints_hold);
    hide(buffer_shape);
    reveal(general::parameters_valid);
    reveal(general::binding);
    let params_u32 = Map::new(
        general::all_u32_set().filter(
            |id: u32| (id as int) < l.params@.len() && l.params@[id as int].kind is ScalarDim,
        ),
        |id: u32|
            match l.params@[id as int].kind {
                CoreParamKind::ScalarDim { dim_id } => general::scalar_dim_param_value(
                    s,
                    inp,
                    dim_id,
                ) as u32,
                _ => 0u32,
            },
    );
    let params_u64 = Map::new(
        general::all_u32_set().filter(
            |id: u32| (id as int) < l.params@.len() && !(l.params@[id as int].kind is ScalarDim),
        ),
        |id: u32|
            match l.params@[id as int].kind {
                CoreParamKind::Ptr { buf_id } => bases[buf_id as int],
                CoreParamKind::TensorMap { .. } => (((id as int) + 1) * 64) as u64,
                _ => 0u64,
            },
    );
    let ctx = ThreadContext {
        target_arch: l.target_arch,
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
        scalar_choices: |_: nat| 0int,
        params_u32,
        params_u64,
    };
    assert forall|i: int| 0 <= i < l.params@.len() implies match (#[trigger] l.params@[i]).kind {
        CoreParamKind::ScalarDim { dim_id } => {
            let v = general::scalar_dim_param_value(s, inp, dim_id);
            0 <= v <= u32::MAX && ctx.params_u32.dom().contains(i as u32)
                && ctx.params_u32[i as u32] as int == v
        },
        CoreParamKind::TensorMap { .. } => ctx.params_u64.dom().contains(i as u32)
            && ctx.params_u64[i as u32] as int % 64 == 0,
        CoreParamKind::Ptr { .. } => ctx.params_u64.dom().contains(i as u32),
        CoreParamKind::PeerPtrTable { .. } => false,
    } by {
        assert(l.params@[i].param_id == i);
        assert(i <= u32::MAX);
        match l.params@[i].kind {
            CoreParamKind::ScalarDim { dim_id } => {
                if s.domain.dims@.len() > 0 {
                    assert(dim_id < s.domain.dims@.len());
                    let d = s.domain.dims@[dim_id as int];
                    assert(d.min <= (inp.dims)(dim_id) <= d.max <= u32::MAX);
                } else {
                    assert(dim_id < s.domain.scalars@.len());
                    assert(s.domain.scalars@[dim_id as int].dtype == Storage::U32);
                    assert(Storage::U32.bits() == 32);
                    reveal(vstd::arithmetic::power::pow);
                    assert(pow2(32) == 4294967296) by (compute_only);
                    assert(0 <= (inp.scalar_bits)(dim_id) < 4294967296);
                }
            },
            CoreParamKind::TensorMap { .. } => {
                lemma_param_area_ge_len(l.params@);
                assert(i < 8192);
                assert(ctx.params_u64.dom().contains(i as u32));
                assert(ctx.params_u64[i as u32] as int == (i + 1) * 64);
                lemma_mod_multiples_basic(i + 1, 64);
            },
            CoreParamKind::Ptr { .. } | CoreParamKind::PeerPtrTable { .. } => {},
        }
    }
    assert forall|b: u32| b < s.domain.buffers@.len() implies #[trigger] general::buffer_interval(
        s,
        l,
        inp,
        ctx,
        b,
    ) by {
        assert(l.params@[b as int].kind == (CoreParamKind::Ptr { buf_id: b }));
        assert(ctx.params_u64.dom().contains(b));
        assert(ctx.params_u64[b] == bases[b as int]);
        assert(buffer_input_ok(s, inp, b as int));
        let d = buffer_dtype_at(s, b as int);
        assert(element::transferable(d));
        let sh = buffer_shape(s, inp, b as int);
        assert(positive(sh));
        assert(element::width(d) == 2 || element::width(d) == 4);
        assert(bases[b as int] % 16 == 0);
        let sz = size(sh) as int;
        assert(if d is Bf16 {
            2 * sz == sz * 2
        } else {
            4 * sz == sz * 4
        }) by (nonlinear_arith);
        assert(general::buffer_end(s, inp, ctx, b) == (bases[b as int] as int) + sz * (
        element::width(d) as int));
        assert(general::buffer_end(s, inp, ctx, b) <= (bases[b as int] as int) + (
        caps[b as int] as int));
    }
    assert forall|a: u32, b: u32|
        #![trigger ctx.params_u64[a], ctx.params_u64[b]]
        a < s.domain.buffers@.len() && b < s.domain.buffers@.len() && a
            != b implies general::buffer_end(s, inp, ctx, a) <= ctx.params_u64[b] as int
        || general::buffer_end(s, inp, ctx, b) <= ctx.params_u64[a] as int by {
        assert(general::buffer_interval(s, l, inp, ctx, a));
        assert(general::buffer_interval(s, l, inp, ctx, b));
        assert(l.params@[a as int].kind == (CoreParamKind::Ptr { buf_id: a }));
        assert(l.params@[b as int].kind == (CoreParamKind::Ptr { buf_id: b }));
        assert(ctx.params_u64[a] == bases[a as int]);
        assert(ctx.params_u64[b] == bases[b as int]);
        let da = buffer_dtype_at(s, a as int);
        let db = buffer_dtype_at(s, b as int);
        let sza = size(buffer_shape(s, inp, a as int)) as int;
        let szb = size(buffer_shape(s, inp, b as int)) as int;
        assert(if da is Bf16 {
            2 * sza == sza * 2
        } else {
            4 * sza == sza * 4
        }) by (nonlinear_arith);
        assert(if db is Bf16 {
            2 * szb == szb * 2
        } else {
            4 * szb == szb * 4
        }) by (nonlinear_arith);
        assert(general::buffer_end(s, inp, ctx, a) == (bases[a as int] as int) + sza * (
        element::width(da) as int));
        assert(general::buffer_end(s, inp, ctx, b) == (bases[b as int] as int) + szb * (
        element::width(db) as int));
        assert(general::buffer_end(s, inp, ctx, a) <= (bases[a as int] as int) + (
        caps[a as int] as int));
        assert(general::buffer_end(s, inp, ctx, b) <= (bases[b as int] as int) + (
        caps[b as int] as int));
    }
    let mem = lemma_general_input_mem(s, l, inp, ctx);
    assert(general::binding(s, l, inp, ctx, mem));
}

/// Verify `forall|inp| input_valid(s, &inp) ==> exists|base, mem| general::binding(s, l, &inp, base, mem)`.
pub(crate) fn check_binding_realizable(s: &OpSpec, l: &CoreLaunch) -> (ok: bool)
    requires
        general::parameters_valid(s, l),
    ensures
        ok ==> forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                general::binding(s, l, &inp, base, mem),
{
    if s.domain.dims.len() > u32::MAX as usize {
        return false;
    }
    let mut di: usize = 0;
    while di < s.domain.dims.len()
        invariant
            di <= s.domain.dims@.len() <= u32::MAX,
            forall|k: int|
                0 <= k < di ==> (#[trigger] s.domain.dims@[k]).multiple_of > 0
                    && s.domain.dims@[k].min <= s.domain.dims@[k].max <= u32::MAX,
        decreases s.domain.dims.len() - di,
    {
        let d = s.domain.dims[di];
        if d.multiple_of == 0 || d.min > d.max || d.max > u32::MAX as u64 {
            return false;
        }
        di += 1;
    }
    let nbufs = s.domain.buffers.len();
    let mut bases: Vec<u64> = Vec::with_capacity(nbufs);
    let mut caps: Vec<u64> = Vec::with_capacity(nbufs);
    let mut cursor: u64 = 4096;
    let mut b: usize = 0;
    while b < nbufs
        invariant
            b <= nbufs == s.domain.buffers@.len(),
            bases@.len() == b,
            caps@.len() == b,
            cursor % 16 == 0,
            cursor <= 1_152_921_504_606_846_976,
            general::parameters_valid(s, l),
            s.domain.dims@.len() <= u32::MAX,
            forall|k: int|
                0 <= k < s.domain.dims@.len() ==> (#[trigger] s.domain.dims@[k]).multiple_of > 0
                    && s.domain.dims@[k].min <= s.domain.dims@[k].max <= u32::MAX,
            forall|k: int|
                0 <= k < b ==> {
                    &&& (#[trigger] bases@[k]) % 16 == 0
                    &&& (bases@[k] as int) + (caps@[k] as int) <= cursor as int
                    &&& forall|inp: InputState| #[trigger]
                        input_valid(s, &inp) ==> (size(buffer_shape(s, &inp, k)) as int) * (
                        element::width(buffer_dtype_at(s, k)) as int) <= caps@[k] as int
                },
            forall|x: int, y: int|
                0 <= x < y < b ==> (bases@[x] as int) + (caps@[x] as int) <= bases@[y] as int,
        decreases nbufs - b,
    {
        let buf = &s.domain.buffers[b];
        if !elem_supported(buf.dtype) || buf.shape.is_empty() {
            return false;
        }
        let mut max_elems: u64 = 1;
        let mut ax: usize = buf.shape.len();
        while ax > 0
            invariant
                b < nbufs == s.domain.buffers@.len(),
                buf == &s.domain.buffers@[b as int],
                0 <= ax <= buf.shape@.len(),
                max_elems <= 1_152_921_504_606_846_976,
                s.domain.dims@.len() <= u32::MAX,
                forall|k: int|
                    0 <= k < s.domain.dims@.len() ==> (#[trigger] s.domain.dims@[k]).multiple_of > 0
                        && s.domain.dims@[k].min <= s.domain.dims@[k].max <= u32::MAX,
                forall|inp: InputState| #[trigger]
                    input_valid(s, &inp) ==> size(buffer_shape(s, &inp, b as int).skip(ax as int))
                        <= max_elems as nat,
            decreases ax,
        {
            ax -= 1;
            let Some(ax_hi) = eval_extent_max(&s.domain.dims, &buf.shape[ax]) else {
                return false;
            };
            let Some(next_elems) = max_elems.checked_mul(ax_hi) else {
                return false;
            };
            if next_elems > 1_152_921_504_606_846_976 {
                return false;
            }
            proof {
                assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies size(
                    buffer_shape(s, &inp, b as int).skip(ax as int),
                ) <= next_elems as nat by {
                    assert(buffer_input_ok(s, &inp, b as int));
                    let sh = buffer_shape(s, &inp, b as int);
                    assert(sh.len() == buf.shape@.len());
                    let sub = sh.skip(ax as int);
                    assert(sub.len() == sh.len() - ax);
                    assert(sub[0] == sh[ax as int]);
                    assert(env_matches_dims(s.domain.dims@, inp.dims)) by {
                        assert(domain_assumptions(s, &inp));
                        assert forall|id: u32|
                            (id as int) < s.domain.dims@.len() implies s.domain.dims@[id as int].min
                            <= #[trigger] (inp.dims)(id) <= s.domain.dims@[id as int].max && (
                        inp.dims)(id) % (s.domain.dims@[id as int].multiple_of as int) == 0 by {
                            let i = id as int;
                            let d = s.domain.dims@[i];
                            assert((i as u32) == id);
                            assert(d.min <= (inp.dims)(i as u32) <= d.max);
                        }
                    }
                    assert(sub[0] == extent(buf.shape@[ax as int], inp.dims));
                    assert(0 < sub[0] <= ax_hi as int);
                    assert(sub.skip(1) =~= sh.skip((ax + 1) as int));
                    let tail_sz = size(sh.skip((ax + 1) as int));
                    assert(tail_sz <= max_elems as nat);
                    assert((sub[0] as nat) * tail_sz <= (ax_hi as nat) * (max_elems as nat))
                        by (nonlinear_arith)
                        requires
                            0 < sub[0] <= ax_hi as int,
                            0 <= tail_sz <= max_elems as nat,
                    ;
                }
            }
            max_elems = next_elems;
        }
        let w = elem_width_u64(buf.dtype);
        let Some(raw_bytes) = max_elems.checked_mul(w) else {
            return false;
        };
        let Some(cap) = align_up_u64(raw_bytes, 16) else {
            return false;
        };
        let Some(next_cursor) = cursor.checked_add(cap) else {
            return false;
        };
        if next_cursor > 1_152_921_504_606_846_976 {
            return false;
        }
        proof {
            assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies (size(
                buffer_shape(s, &inp, b as int),
            ) as int) * (element::width(buffer_dtype_at(s, b as int)) as int) <= cap as int by {
                assert(buffer_shape(s, &inp, b as int).skip(0) =~= buffer_shape(s, &inp, b as int));
                assert(size(buffer_shape(s, &inp, b as int)) <= max_elems as nat);
                assert((size(buffer_shape(s, &inp, b as int)) as int) * (w as int) <= (
                max_elems as int) * (w as int)) by (nonlinear_arith)
                    requires
                        size(buffer_shape(s, &inp, b as int)) <= max_elems as nat,
                        w == 2 || w == 4,
                ;
                assert(raw_bytes <= cap);
            }
        }
        bases.push(cursor);
        caps.push(cap);
        cursor = next_cursor;
        b += 1;
    }
    proof {
        assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
            base: ThreadContext,
            mem: Map<int, int>,
        |
            general::binding(s, l, &inp, base, mem) by {
            lemma_construct_general_binding(s, l, &inp, bases@, caps@);
        }
    }
    true
}

fn scan_has_setmaxnreg(lines: &Vec<FlatPtxLine>) -> (has_smnr: bool)
    ensures
        has_smnr == general::has_setmaxnreg_site(lines@),
{
    let mut has_smnr = false;
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            has_smnr == exists|k: int|
                0 <= k < i && match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } } => true,
                    _ => false,
                },
        decreases lines.len() - i,
    {
        if matches!(&lines[i], FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }) {
            has_smnr = true;
        }
        i += 1;
    }
    proof {
        reveal(general::has_setmaxnreg_site);
    }
    has_smnr
}

} // verus!
