//! Verified executable extractors for `PrefetchLayout`, `PfSymEnv`, leader-guarded
//! barrier initialization (`pf_init_valid`), and `stages - 1` prologue TMA prefetch
//! (`pf_pro_valid`).
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Verified check that a declared shared region `reg` meets byte and alignment bounds.
fn pf_check_shared_region(
    l: &CoreLaunch,
    reg: u32,
    min_bytes: u64,
    max_bytes: Option<u64>,
    align: u32,
) -> (ok: bool)
    requires
        align > 0,
    ensures
        ok ==> exists|i: int|
            placement::names(l.shared_regions@, reg, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= min_bytes as nat && (match max_bytes {
                Some(mx) => placement::region_bytes(l, l.shared_regions@[i]) <= mx as nat,
                None => true,
            }) && l.shared_regions@[i].align_bytes >= align && l.shared_regions@[i].align_bytes
                % align == 0,
{
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            0 <= i <= l.shared_regions@.len(),
            align > 0,
        decreases l.shared_regions@.len() - i,
    {
        let d = &l.shared_regions[i];
        if d.region_id == reg {
            let bytes: u64 = if d.is_extern {
                l.dynamic_smem_bytes as u64
            } else {
                pf_mul_u64(d.elem_bytes, d.count)
            };
            let max_ok = match max_bytes {
                Some(mx) => bytes <= mx,
                None => true,
            };
            if bytes >= min_bytes && max_ok && d.align_bytes >= align && d.align_bytes % align
                == 0 {
                proof {
                    assert(placement::names(l.shared_regions@, reg, i as int));
                }
                return true;
            }
            return false;
        }
        i += 1;
    }
    false
}

/// Find a 2D `Xor128B` tensor-map parameter bound to `buf_id` with `box_dims[0] == box0`.
fn pf_find_tma_param(l: &CoreLaunch, buf_id: u32, box0: u32) -> (out: Option<(u32, u32, u32)>)
    ensures
        out is Some ==> {
            let (pid, mid, box1) = out->Some_0;
            &&& (pid as int) < l.params@.len() && (mid as int) < l.tensor_maps@.len()
            &&& l.params@[pid as int].kind == (CoreParamKind::TensorMap { map_id: mid })
            &&& l.tensor_maps@[mid as int].buf_id == buf_id
            &&& l.tensor_maps@[mid as int].swizzle == SwizzleKind::Xor128B
            &&& l.tensor_maps@[mid as int].box_dims@ == seq![box0, box1]
            &&& l.tensor_maps@[mid as int].elem_strides@ == seq![1u32, 1u32]
        },
{
    let mut pid: usize = 0;
    while pid < l.params.len() && pid <= u32::MAX as usize
        invariant
            0 <= pid <= l.params@.len(),
        decreases l.params@.len() - pid,
    {
        if let CoreParamKind::TensorMap { map_id } = l.params[pid].kind {
            if (map_id as usize) < l.tensor_maps.len() {
                let m = &l.tensor_maps[map_id as usize];
                if m.buf_id == buf_id && matches!(m.swizzle, SwizzleKind::Xor128B)
                    && m.box_dims.len() == 2 && m.box_dims[0] == box0 && m.elem_strides.len() == 2
                    && m.elem_strides[0] == 1 && m.elem_strides[1] == 1 {
                    let box1 = m.box_dims[1];
                    proof {
                        assert(m.box_dims@ =~= seq![box0, box1]);
                        assert(m.elem_strides@ =~= seq![1u32, 1u32]);
                    }
                    return Some((pid as u32, map_id, box1));
                }
            }
        }
        pid += 1;
    }
    None
}

/// Discover `(stages, full_region, empty_region, epi_bar_region)` from init-block lines.
fn pf_scan_init_meta(lines: &Vec<FlatPtxLine>, num_threads: u32, is_tma: bool) -> (out: Option<
    (u32, u32, u32, Option<u32>),
>)
    ensures
        out is Some ==> (out->Some_0).0 <= 16,
{
    let mut reg_of: Vec<Option<u32>> = Vec::new();
    let mut r_limit: usize = 0;
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            0 <= i <= lines@.len(),
        decreases lines@.len() - i,
    {
        if let FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r, .. } } = lines[i] {
            if (dst_r.id as usize) >= r_limit {
                r_limit = (dst_r.id as usize).saturating_add(1);
            }
        }
        if matches!(lines[i], FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
            break;
        }
        i += 1;
    }
    if r_limit > 256 {
        return None;
    }
    let mut k: usize = 0;
    while k < r_limit
        invariant
            0 <= k <= r_limit,
            reg_of@.len() == k,
        decreases r_limit - k,
    {
        reg_of.push(None);
        k += 1;
    }
    let mut stages: u32 = 0;
    let mut full_reg: Option<u32> = None;
    let mut empty_reg: Option<u32> = None;
    let mut epi_reg: Option<u32> = None;
    let mut pc: usize = 0;
    while pc < lines.len()
        invariant
            0 <= pc <= lines@.len(),
            reg_of@.len() == r_limit,
            stages <= 16,
        decreases lines@.len() - pc,
    {
        match lines[pc] {
            FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r, region_id } } => {
                if (dst_r.id as usize) < reg_of.len() {
                    reg_of.set(dst_r.id as usize, Some(region_id));
                }
            },
            FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { target, expected_arrivals } } => {
                match target {
                    MbarTarget::StaticRegion { region_id } => {
                        if is_tma && expected_arrivals == num_threads && epi_reg.is_none() {
                            epi_reg = Some(region_id);
                        }
                    },
                    MbarTarget::AddrReg { addr } => {
                        if expected_arrivals == 1 {
                            if stages >= 16 {
                                return None;
                            }
                            stages += 1;
                            if full_reg.is_none() && (addr.id as usize) < reg_of.len() {
                                full_reg = reg_of[addr.id as usize];
                            }
                        } else if expected_arrivals == num_threads && empty_reg.is_none() && (
                        addr.id as usize) < reg_of.len() {
                            empty_reg = reg_of[addr.id as usize];
                        }
                    },
                }
            },
            FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster } => break,
            _ => {},
        }
        pc += 1;
    }
    let fr = full_reg?;
    let er = empty_reg?;
    if is_tma && epi_reg.is_none() {
        return None;
    }
    Some(
        (
            stages,
            fr,
            er,
            if is_tma {
                epi_reg
            } else {
                None
            },
        ),
    )
}

/// Extract and verify `PrefetchLayout` directly from `(s, l, cs, lines)`.
pub(super) fn pf_extract_layout(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    lines: &Vec<FlatPtxLine>,
) -> (out: Option<PrefetchLayout>)
    requires
        cs.valid(s),
    ensures
        out is Some ==> out->Some_0.valid(s, l, cs),
{
    if !cs.batch_dims.is_empty() || !matches!(cs.out_dtype, Storage::Bf16)
        || !matches!(cs.epilogue, EpilogueOp::Identity) {
        return None;
    }
    let (m64, n64, k64) = match (cs.m_dim, cs.n_dim, cs.k_dim) {
        (DimSource::Const(m), DimSource::Const(n), DimSource::Const(k)) => (m, n, k),
        _ => return None,
    };
    if m64 == 0 || n64 == 0 || k64 == 0 || m64 > 1073741824u64 || n64 > 1073741824u64 || k64
        > 1073741824u64 {
        return None;
    }
    let (m_val, n_val, k_val) = (m64 as u32, n64 as u32, k64 as u32);
    let is_tma = if l.block[0] == 128 && l.block[1] == 1 && l.block[2] == 1 {
        true
    } else if l.block[0] == 32 && l.block[1] == 1 && l.block[2] == 1 {
        false
    } else {
        return None;
    };
    let num_threads: u32 = if is_tma {
        128
    } else {
        32
    };
    let (a_param_id, a_map_id, tile_m) = pf_find_tma_param(l, cs.lhs_buf, 64)?;
    let (b_param_id, b_map_id, tile_n) = pf_find_tma_param(l, cs.rhs_buf, 64)?;
    let (c_param_id, c_map_id) = if is_tma {
        let (cp, cm, cm_rows) = pf_find_tma_param(l, cs.out_buf, 64)?;
        if cm_rows != tile_m {
            return None;
        }
        (cp, cm)
    } else {
        (0u32, 0u32)
    };
    if is_tma {
        if tile_m != 64 || (tile_n != 64 && tile_n != 128 && tile_n != 256) {
            return None;
        }
    } else {
        if tile_m != 32 || tile_n != 32 || pf_mul_u64(m_val, n_val) > u32::MAX as u64 {
            return None;
        }
    }
    let (stages, full_region, empty_region, epi_bar_region) = pf_scan_init_meta(
        lines,
        num_threads,
        is_tma,
    )?;
    if is_tma != epi_bar_region.is_some() {
        return None;
    }
    if stages < 2 || m_val % tile_m != 0 || n_val % tile_n != 0 || k_val % 64 != 0 || (k_val as u64)
        < ((stages - 1) as u64) * 64 {
        return None;
    }
    let g0_ok = match l.grid[0] {
        DimExpr::Const { val } => val == (n_val / tile_n) as u64,
        _ => false,
    };
    let g1_ok = match l.grid[1] {
        DimExpr::Const { val } => val == (m_val / tile_m) as u64,
        _ => false,
    };
    let g2_ok = match l.grid[2] {
        DimExpr::Const { val } => val == 1u64,
        _ => false,
    };
    if !g0_ok || !g1_ok || !g2_ok {
        return None;
    }
    let a_bytes = 2 * tile_m * 64;
    let b_bytes = 2 * tile_n * 64;
    let tx_bytes = a_bytes + b_bytes;
    let b_off = ((a_bytes + 1023) / 1024) * 1024;
    let slot_stride = ((b_off + b_bytes + 1023) / 1024) * 1024;
    let n_blks = if is_tma {
        tile_n / 64
    } else {
        0
    };
    let epi_blk_bytes = if is_tma {
        8192
    } else {
        0
    };
    let pipe_bytes: u64 = pf_mul_u64(stages, slot_stride);
    if tx_bytes > 1048575 || pipe_bytes > 1048576 {
        return None;
    }
    let epi_off = if is_tma {
        pipe_bytes as u32
    } else {
        0
    };
    if is_tma && epi_off % 1024 != 0 {
        return None;
    }
    let needed_arena: u64 = if is_tma {
        (epi_off as u64) + (n_blks as u64) * 8192
    } else {
        pipe_bytes
    };
    if needed_arena > 1048576 {
        return None;
    }
    let mut arena_opt: Option<u32> = None;
    let mut ri: usize = 0;
    while ri < l.shared_regions.len()
        invariant
            0 <= ri <= l.shared_regions@.len(),
        decreases l.shared_regions@.len() - ri,
    {
        let d = &l.shared_regions[ri];
        let rid = d.region_id;
        let is_epi_r = match epi_bar_region {
            Some(eb) => rid == eb,
            None => false,
        };
        if rid != full_region && rid != empty_region && !is_epi_r && d.align_bytes >= 1024
            && d.align_bytes % 1024 == 0 {
            arena_opt = Some(rid);
            break;
        }
        ri += 1;
    }
    let arena_region = arena_opt?;
    if full_region == empty_region || full_region == arena_region || empty_region == arena_region {
        return None;
    }
    if !pf_check_shared_region(l, full_region, (stages as u64) * 8, None, 8)
        || !pf_check_shared_region(l, empty_region, (stages as u64) * 8, None, 8)
        || !pf_check_shared_region(l, arena_region, needed_arena, Some(1048576), 1024) {
        return None;
    }
    if let Some(eb) = epi_bar_region {
        if eb == full_region || eb == empty_region || eb == arena_region || !pf_check_shared_region(
            l,
            eb,
            8,
            None,
            8,
        ) {
            return None;
        }
    }
    let lay = PrefetchLayout {
        num_threads,
        stages,
        tile_m,
        tile_n,
        tile_k: 64,
        k_steps: 4,
        m_val,
        n_val,
        k_val,
        full_region,
        empty_region,
        arena_region,
        epi_bar_region,
        a_bytes,
        b_bytes,
        b_off,
        slot_stride,
        tx_bytes,
        epi_off,
        epi_blk_bytes,
        n_blks,
        a_map_id,
        b_map_id,
        c_map_id,
        a_param_id,
        b_param_id,
        c_param_id,
        lhs_buf: cs.lhs_buf,
        rhs_buf: cs.rhs_buf,
        out_buf: cs.out_buf,
    };
    proof {
        reveal(PrefetchLayout::valid);
        assert(l.block == [num_threads, 1u32, 1u32]);
        assert(block_threads(l) == num_threads as nat);
        assert(l.grid[0] == (DimExpr::Const { val: (lay.n_val / lay.tile_n) as u64 }));
        assert(l.grid[1] == (DimExpr::Const { val: (lay.m_val / lay.tile_m) as u64 }));
        assert(l.grid[2] == (DimExpr::Const { val: 1u64 }));
        assert(lay.a_bytes <= lay.b_off && lay.b_off % 1024 == 0);
        assert(lay.b_off + lay.b_bytes <= lay.slot_stride && lay.slot_stride % 1024 == 0);
        assert((lay.stages as int) * (lay.slot_stride as int) <= 1048576);
        assert(is_tma ==> lay.epi_off % 1024 == 0 && (lay.epi_off as int) >= (lay.stages as int) * (
        lay.slot_stride as int));
        assert(l.tensor_maps@[lay.a_map_id as int].box_dims@ == seq![lay.tile_k, lay.tile_m]);
        assert(l.tensor_maps@[lay.b_map_id as int].box_dims@ == seq![lay.tile_k, lay.tile_n]);
        assert(is_tma ==> l.tensor_maps@[lay.c_map_id as int].box_dims@ == seq![64u32, lay.tile_m]);
        assert(lay.full_region == full_region && lay.empty_region == empty_region
            && lay.arena_region == arena_region && lay.stages == stages && ((stages as u64)
            * 8) as nat == (lay.stages as nat) * 8);
        assert(exists|i: int|
            placement::names(l.shared_regions@, lay.full_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (lay.stages as nat) * 8 && l.shared_regions@[i].align_bytes >= 8
                && l.shared_regions@[i].align_bytes % 8 == 0);
        assert(exists|i: int|
            placement::names(l.shared_regions@, lay.empty_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (lay.stages as nat) * 8 && l.shared_regions@[i].align_bytes >= 8
                && l.shared_regions@[i].align_bytes % 8 == 0);
        assert(exists|i: int|
            placement::names(l.shared_regions@, lay.arena_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (if is_tma {
                (lay.epi_off as nat) + (lay.n_blks as nat) * 8192
            } else {
                (lay.stages as nat) * (lay.slot_stride as nat)
            }) && placement::region_bytes(l, l.shared_regions@[i]) <= 1048576 && (
            l.shared_regions@[i].align_bytes as int) % 1024 == 0);
        if let Some(eb) = lay.epi_bar_region {
            assert(exists|i: int|
                placement::names(l.shared_regions@, eb, i) && placement::region_bytes(
                    l,
                    l.shared_regions@[i],
                ) >= 8 && l.shared_regions@[i].align_bytes >= 8 && l.shared_regions@[i].align_bytes
                    % 8 == 0);
        }
        assert(lay.m_val <= 1073741824 && lay.n_val <= 1073741824 && lay.k_val <= 1073741824);
        assert(lay.valid(s, l, cs));
    }
    Some(lay)
}

/// Construct `PfSymEnv` directly from `lay`.
pub(super) fn pf_make_env(lay: &PrefetchLayout) -> (env: PfSymEnv)
    ensures
        pf_env_matches_lay(env, *lay),
{
    PfSymEnv {
        num_threads: lay.num_threads,
        stages: lay.stages,
        tile_m: lay.tile_m,
        tile_n: lay.tile_n,
        m_val: lay.m_val,
        n_val: lay.n_val,
        k_val: lay.k_val,
        arena_region: lay.arena_region,
        full_region: lay.full_region,
        empty_region: lay.empty_region,
        slot_stride: lay.slot_stride,
        epi_off: lay.epi_off,
        n_blks: lay.n_blks,
        out_buf: lay.out_buf,
    }
}

} // verus!
