//! Hint-free static extraction and certification of `TcGeo::valid` from
//! `(OpSpec, CoreLaunch, TcOnlineSpec, FlatPtxLine)`.
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

fn align128_u32(n: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> out->Some_0 >= n && out->Some_0 % 128 == 0,
{
    let added = n.checked_add(127)?;
    let q = added / 128;
    let res = q.checked_mul(128)?;
    proof {
        lemma_fundamental_div_mod(added as int, 128);
        lemma_mod_bound(added as int, 128);
        lemma_mod_multiples_basic(q as int, 128);
        assert(res as int == 128 * (q as int)) by (nonlinear_arith)
            requires
                res as int == (q as int) * 128,
        ;
    }
    Some(res)
}

fn find_tmap_4d(l: &CoreLaunch, buf_id: u32, box_rows: u32) -> (out: Option<(u32, u32)>)
    ensures
        out is Some ==> tmap_4d_ok(l, out->Some_0.0, out->Some_0.1, buf_id, box_rows),
{
    let mut pi: usize = 0;
    while pi < l.params.len()
        invariant
            pi <= l.params@.len(),
        decreases l.params.len() - pi,
    {
        if let CoreParamKind::TensorMap { map_id } = l.params[pi].kind {
            let mi = map_id as usize;
            if mi < l.tensor_maps.len() {
                let m = &l.tensor_maps[mi];
                if m.buf_id == buf_id && matches!(m.swizzle, SwizzleKind::Xor128B)
                    && m.box_dims.len() == 4 && m.elem_strides.len() == 4 && m.box_dims[0] == 64
                    && m.box_dims[1] == box_rows && m.box_dims[2] == 1 && m.box_dims[3] == 1
                    && m.elem_strides[0] == 1 && m.elem_strides[1] == 1 && m.elem_strides[2] == 1
                    && m.elem_strides[3] == 1 {
                    if pi <= u32::MAX as usize {
                        proof {
                            assert(m.box_dims@ =~= seq![64u32, box_rows, 1u32, 1u32]);
                            assert(m.elem_strides@ =~= seq![1u32, 1u32, 1u32, 1u32]);
                        }
                        return Some((pi as u32, map_id));
                    }
                }
            }
        }
        pi += 1;
    }
    None
}

fn region_bytes_exec(l: &CoreLaunch, d: &CoreSharedDecl) -> (b: Option<u64>)
    ensures
        b is Some ==> b->Some_0 as nat == placement::region_bytes(l, *d),
{
    if d.is_extern {
        Some(l.dynamic_smem_bytes as u64)
    } else {
        (d.elem_bytes as u64).checked_mul(d.count as u64)
    }
}

fn check_region_exec(l: &CoreLaunch, rid: u32, min_bytes: u64, min_align: u32) -> (ok: bool)
    requires
        min_align > 0,
    ensures
        ok ==> region_ok(l, rid, min_bytes as nat, min_align),
{
    if min_align == 0 {
        return false;
    }
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            min_align > 0,
            i <= l.shared_regions@.len(),
        decreases l.shared_regions.len() - i,
    {
        let d = &l.shared_regions[i];
        if d.region_id == rid {
            let Some(bytes) = region_bytes_exec(l, d) else {
                return false;
            };
            if bytes >= min_bytes && bytes <= 1_048_576 && d.align_bytes >= min_align
                && d.align_bytes % min_align == 0 {
                proof {
                    assert(placement::names(l.shared_regions@, rid, i as int));
                }
                return true;
            }
            return false;
        }
        i += 1;
    }
    false
}

fn find_pow2_shift(v: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> out->Some_0 < 31 && (1u32 << out->Some_0) == v,
{
    let mut sh: u32 = 0;
    while sh < 31
        invariant
            sh <= 31,
        decreases 31 - sh,
    {
        if (1u32 << sh) == v {
            return Some(sh);
        }
        sh += 1;
    }
    None
}

fn detect_backend_and_rev(lines: &Vec<FlatPtxLine>) -> (out: (TcBackend, bool))
    ensures
        !matches!(out.0, TcBackend::Wgmma) ==> !out.1,
{
    let mut has_wgmma = false;
    let mut has_sub = false;
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
        decreases lines.len() - i,
    {
        match &lines[i] {
            FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { .. } } => {
                has_wgmma = true;
            },
            FlatPtxLine::Inst { inst: KernelInst::SubU32 { .. } } => {
                has_sub = true;
            },
            _ => {},
        }
        i += 1;
    }
    let backend = if has_wgmma {
        TcBackend::Wgmma
    } else {
        TcBackend::MmaSync
    };
    (backend, has_wgmma && has_sub)
}

#[allow(clippy::manual_range_contains)]
fn find_shared_regions(l: &CoreLaunch) -> (out: Option<(u32, u32, u32, u32, u32, u32)>) {
    let mut q_bar: Option<u32> = None;
    let mut full: Option<(u32, u32)> = None;
    let mut empty: Option<(u32, u32)> = None;
    let mut arena: Option<(u32, u32)> = None;
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            i <= l.shared_regions@.len(),
        decreases l.shared_regions.len() - i,
    {
        let d = &l.shared_regions[i];
        let Some(bytes) = region_bytes_exec(l, d) else {
            return None;
        };
        if d.is_extern {
            if bytes <= u32::MAX as u64 {
                arena = Some((d.region_id, bytes as u32));
            }
        } else if bytes == 8 && q_bar.is_none() {
            q_bar = Some(d.region_id);
        } else if bytes >= 16 && bytes <= 64 && bytes % 8 == 0 {
            let stgs = (bytes / 8) as u32;
            if full.is_none() {
                full = Some((d.region_id, stgs));
            } else if empty.is_none() {
                empty = Some((d.region_id, stgs));
            }
        }
        i += 1;
    }
    match (q_bar, full, empty, arena) {
        (Some(qb), Some((fr, fs)), Some((er, es)), Some((ar, ab))) if fs == es => {
            Some((qb, fr, er, ar, fs, ab))
        },
        _ => None,
    }
}

/// Extract and formally certify `TcGeo::valid` for `(s, l, sp, lines)` with a
/// chosen `swap_grid_xy` flag (hint-free caller tries `false`, then `true` if needed).
#[allow(clippy::manual_range_contains)]
pub(crate) fn extract_tc_geo(
    s: &OpSpec,
    l: &CoreLaunch,
    sp: &TcOnlineSpec,
    lines: &Vec<FlatPtxLine>,
    swap_grid_xy: bool,
) -> (out: Option<TcGeo>)
    requires
        sp.valid(s),
    ensures
        out is Some ==> out->Some_0.valid(s, l, sp),
{
    let (backend, reversed_q) = detect_backend_and_rev(lines);
    let wgmma = matches!(backend, TcBackend::Wgmma);
    if wgmma && !matches!(l.target_arch, TargetArch::Sm90a) {
        return None;
    }
    if sp.feat_dim != 64 && sp.feat_dim != 128 {
        return None;
    }
    let d_halves = sp.feat_dim / 64;
    let g_shift = find_pow2_shift(sp.per_group)?;
    if l.block.len() != 3 || l.block[1] != 1 || l.block[2] != 1 || l.grid.len() != 3 {
        return None;
    }
    let num_threads = l.block[0];
    let (n_wgs, br, bc, kv_half_bytes): (u32, u32, u32, u32) = if wgmma {
        if num_threads == 128 {
            (1, 64, 64, 8192)
        } else if num_threads == 256 {
            (2, 128, 64, 8192)
        } else {
            return None;
        }
    } else if num_threads == 128 {
        (1, 64, 32, 4096)
    } else {
        return None;
    };
    if sp.seq_len == 0 || sp.seq_len > 4096 || sp.seq_len % (br as u64) != 0 {
        return None;
    }
    let q_blocks = sp.seq_len / (br as u64);
    let max_iters = sp.seq_len / (bc as u64);
    if q_blocks == 0 || max_iters > 128 {
        return None;
    }
    if !tc_budget_sufficient(
        sp.seq_len as u32,
        max_iters as u32,
        sp.feat_dim,
        sp.out_dtype,
        sp.abs_tol,
    ) {
        return None;
    }
    let grid_x: u64 = if swap_grid_xy {
        sp.heads as u64
    } else {
        q_blocks
    };
    let grid_y: u64 = if swap_grid_xy {
        q_blocks
    } else {
        sp.heads as u64
    };
    let grid_ok = matches!(&l.grid[0], DimExpr::Const { val } if *val == grid_x)
        && matches!(&l.grid[1], DimExpr::Const { val } if *val == grid_y)
        && matches!(&l.grid[2], DimExpr::Const { val } if *val == sp.batch);
    if !grid_ok {
        return None;
    }
    let (q_param_id, q_map_id) = find_tmap_4d(l, sp.q_buf, 64)?;
    let (k_param_id, k_map_id) = find_tmap_4d(l, sp.k_buf, bc)?;
    let (v_param_id, v_map_id) = find_tmap_4d(l, sp.v_buf, bc)?;
    let (o_param_id, o_map_id) = find_tmap_4d(l, sp.out_buf, 64)?;
    let (q_bar_region, full_region, empty_region, arena_region, stages, arena_bytes) =
        find_shared_regions(l)?;
    if stages < 2 || stages > 8 || arena_bytes > 1_048_576 {
        return None;
    }
    if q_bar_region == full_region || q_bar_region == empty_region || q_bar_region == arena_region
        || full_region == empty_region || full_region == arena_region || empty_region
        == arena_region {
        return None;
    }
    if !check_region_exec(l, q_bar_region, 8, 8) || !check_region_exec(
        l,
        full_region,
        (stages as u64) * 8,
        8,
    ) || !check_region_exec(l, empty_region, (stages as u64) * 8, 8) || !check_region_exec(
        l,
        arena_region,
        arena_bytes as u64,
        1024,
    ) {
        return None;
    }
    let q_wg_bytes = 64u32 * sp.feat_dim * 2u32;
    proof {
        assert(q_wg_bytes == 8192 || q_wg_bytes == 16384);
        assert(n_wgs == 1 || n_wgs == 2);
    }
    let q_bytes = n_wgs.checked_mul(q_wg_bytes)?;
    let kv_tile_bytes = bc.checked_mul(sp.feat_dim)?.checked_mul(2u32)?;
    let slot_stride = align128_u32(2u32 * kv_tile_bytes)?;
    let kv_ring_off = align128_u32(q_bytes)?;
    let pipe_end = kv_ring_off.checked_add(stages.checked_mul(slot_stride)?)?;
    let vt_off = if wgmma {
        align128_u32(pipe_end)?
    } else {
        0u32
    };
    if slot_stride % 1024 != 0 || kv_ring_off % 1024 != 0 || (wgmma && vt_off % 1024 != 0) {
        return None;
    }
    if q_bytes > 1_048_575 || 2u32 * kv_tile_bytes > 1_048_575 {
        return None;
    }
    if wgmma {
        let vt_bytes = sp.feat_dim * 64u32 * 2u32;
        let Some(vt_end) = vt_off.checked_add(vt_bytes) else {
            return None;
        };
        if pipe_end > vt_off || vt_end > arena_bytes {
            return None;
        }
    } else if pipe_end > arena_bytes {
        return None;
    }
    let geo = TcGeo {
        backend,
        batch: sp.batch,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        per_group: sp.per_group,
        g_shift,
        seq_len: sp.seq_len,
        feat_dim: sp.feat_dim,
        d_halves,
        n_wgs,
        br,
        bc,
        stages,
        num_threads,
        swap_grid_xy,
        reversed_q,
        q_map_id,
        k_map_id,
        v_map_id,
        o_map_id,
        q_param_id,
        k_param_id,
        v_param_id,
        o_param_id,
        q_bar_region,
        full_region,
        empty_region,
        arena_region,
        q_wg_bytes,
        q_bytes,
        kv_tile_bytes,
        kv_half_bytes,
        slot_stride,
        kv_ring_off,
        vt_off,
        arena_bytes,
    };
    proof {
        reveal(TcGeo::valid);
        assert(l.grid@ =~= seq![
            DimExpr::Const { val: grid_x },
            DimExpr::Const { val: grid_y },
            DimExpr::Const { val: sp.batch },
        ]);
        assert(l.block@ =~= seq![num_threads, 1u32, 1u32]);
        assert(real_dy(
            tc_online_budget_dy(
                geo.seq_len as u32,
                geo.max_kv_iters() as u32,
                geo.feat_dim,
                sp.out_dtype,
            ),
        ) <= real_dy(sp.abs_tol));
    }
    Some(geo)
}

} // verus!
