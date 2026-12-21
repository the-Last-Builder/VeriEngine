//! Verified executable helpers for label lookup, branch-scope non-interference,
//! shared-region & 2D TensorMap validation, and shared scan types (`<= 6` args/fn).
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::super::WgLayout;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::{CoreLaunch, CoreParamKind, SwizzleKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::guards;
use vstd::prelude::*;

verus! {

/// Bundled immutable scan context (`<= 5` args across all walker fns).
#[derive(Copy, Clone)]
pub(super) struct ScanCtx {
    pub lay: WgLayout,
    pub epi_off: u32,
    pub c_pid: Option<u32>,
}

/// Static layout invariants assumed by every symbolic scanner after `check_layout_valid`.
pub(super) open spec fn scan_ctx_wf(ctx: ScanCtx) -> bool {
    &&& ctx.lay.k_val <= u32::MAX as u64
    &&& 1 <= ctx.lay.cons_wgs <= 16
    &&& 2 <= ctx.lay.stages < 4096
    &&& (ctx.lay.tile_n == 32 || ctx.lay.tile_n == 64)
    &&& 1 <= ctx.lay.k_steps <= 4
    &&& ctx.lay.a_off == 0
    &&& (ctx.lay.a_bytes as int) + (ctx.lay.b_bytes as int) <= 1048575
    &&& ctx.lay.full_region != ctx.lay.empty_region
    &&& ctx.lay.full_region != ctx.lay.arena_region
    &&& ctx.lay.empty_region != ctx.lay.arena_region
}

/// Bundled expectation for `wg_tensor_map_2d_ok`.
#[derive(Copy, Clone)]
pub(super) struct TmaMapExpect {
    pub map_id: u32,
    pub param_id: u32,
    pub buf_id: u32,
    pub box0: u32,
    pub box1: u32,
    pub swizzle: SwizzleKind,
}

/// Bundled expectation for `wg_shared_region_ok`.
#[derive(Copy, Clone)]
pub(super) struct SharedExpect {
    pub region_id: u32,
    pub require_static: bool,
    pub min_align: u32,
    pub min_bytes: u64,
    pub max_bytes: u64,
}

/// Spec view of a `Vec<ExecWgSymFile>` as `Seq<WgSymFile>`.
pub(super) open spec fn sym_vec_view(syms: Seq<ExecWgSymFile>) -> Seq<WgSymFile> {
    Seq::new(syms.len(), |i: int| syms[i]@)
}

/// Dimension + well-formedness predicate for one `ExecWgSymFile`.
pub(super) open spec fn exec_sym_dims_wf(
    ctx: ScanCtx,
    p: &KernelProgram,
    f: ExecWgSymFile,
) -> bool {
    &&& f.r@.len() == p.reg_r_count as nat
    &&& f.rd@.len() == p.reg_rd_count as nat
    &&& f.p@.len() == p.reg_p_count as nat
    &&& wg_sym_file_wf(ctx.lay, ctx.epi_off, f@)
}

/// Executable mirror of `spec_find_label`.
pub(super) fn exec_find_label(lines: &Vec<FlatPtxLine>, label: u32) -> (out: Option<usize>)
    ensures
        match out {
            Some(idx) => spec_find_label(lines@, label) == Some(idx as nat) && idx < lines@.len(),
            None => spec_find_label(lines@, label) is None,
        },
{
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            0 <= i <= lines@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] lines@[k]) != (FlatPtxLine::Label { id: label }),
        decreases lines@.len() - i,
    {
        if let FlatPtxLine::Label { id } = lines[i] {
            if id == label {
                proof {
                    lemma_find_label_from_first(lines@, label, 0, i as int);
                }
                return Some(i);
            }
        }
        i += 1;
    }
    proof {
        lemma_find_label_none(lines@, label, 0);
    }
    None
}

proof fn lemma_find_label_from_first(lines: Seq<FlatPtxLine>, label: u32, start: int, idx: int)
    requires
        0 <= start <= idx < lines.len(),
        lines[idx] == (FlatPtxLine::Label { id: label }),
        forall|k: int| start <= k < idx ==> lines[k] != (FlatPtxLine::Label { id: label }),
    ensures
        spec_find_label_from(lines, label, start as nat) == Some(idx as nat),
    decreases idx - start,
{
    if start < idx {
        lemma_find_label_from_first(lines, label, start + 1, idx);
    }
}

proof fn lemma_find_label_none(lines: Seq<FlatPtxLine>, label: u32, start: int)
    requires
        0 <= start <= lines.len(),
        forall|k: int| start <= k < lines.len() ==> lines[k] != (FlatPtxLine::Label { id: label }),
    ensures
        spec_find_label_from(lines, label, start as nat) is None,
    decreases lines.len() - start,
{
    if start < lines.len() {
        lemma_find_label_none(lines, label, start + 1);
    }
}

/// Executable mirror of `line_in_scope`.
pub(super) fn exec_line_in_scope(line: &FlatPtxLine, scope: CollectiveScope) -> (ok: bool)
    ensures
        ok == line_in_scope(*line, scope),
{
    match line {
        FlatPtxLine::Inst { inst } => match scope {
            CollectiveScope::Block => matches!(inst, KernelInst::BarSync),
            CollectiveScope::Warp => matches!(
                inst,
                KernelInst::ShflSyncBflyF32 { .. }
                    | KernelInst::LdMatrixX4B16 { .. }
                    | KernelInst::StMatrixX4B16 { .. }
                    | KernelInst::MmaSyncBf16M16N8K16 { .. }
            ),
            CollectiveScope::Warpgroup => matches!(
                inst,
                KernelInst::WgmmaMmaAsyncSsBf16 { .. }
                    | KernelInst::WgmmaMmaAsyncRsBf16 { .. }
                    | KernelInst::WgmmaFence
                    | KernelInst::WgmmaCommitGroup
                    | KernelInst::WgmmaWaitGroup { .. }
                    | KernelInst::SetMaxNReg { .. }
            ),
        },
        _ => false,
    }
}

/// Executable mirror of `guards::join(lines@, bpc as int)`.
pub(super) fn exec_join(lines: &Vec<FlatPtxLine>, bpc: usize) -> (res: usize)
    requires
        bpc < lines@.len(),
    ensures
        res as int == guards::join(lines@, bpc as int),
        res < lines@.len(),
{
    match lines[bpc] {
        FlatPtxLine::BranchIf { target_label, .. } => match exec_find_label(lines, target_label) {
            Some(t) if bpc < t && t < lines.len() => match lines[t - 1] {
                FlatPtxLine::Branch { target_label: u_lbl } => match exec_find_label(lines, u_lbl) {
                    Some(u) if t < u && u < lines.len() => u,
                    _ => t,
                },
                _ => t,
            },
            _ => bpc,
        },
        _ => bpc,
    }
}

/// Verify `!branch_controls_scope(lines@, bpc as int, scope)`.
pub(super) fn exec_check_no_scope(
    lines: &Vec<FlatPtxLine>,
    bpc: usize,
    scope: CollectiveScope,
) -> (ok: bool)
    requires
        bpc < lines@.len(),
    ensures
        ok ==> !branch_controls_scope(lines@, bpc as int, scope),
{
    if !matches!(lines[bpc], FlatPtxLine::BranchIf { .. }) {
        return true;
    }
    let j = exec_join(lines, bpc);
    if j <= bpc || j - bpc <= 1 {
        return true;
    }
    let mut i: usize = bpc + 1;
    while i < j
        invariant
            bpc + 1 <= i <= j < lines@.len(),
            j as int == guards::join(lines@, bpc as int),
            forall|k: int| (bpc as int) < k < i ==> !line_in_scope(#[trigger] lines@[k], scope),
        decreases j - i,
    {
        if exec_line_in_scope(&lines[i], scope) {
            return false;
        }
        i += 1;
    }
    true
}

/// Verify `wg_shared_region_ok`.
pub(super) fn exec_check_shared_region(l: &CoreLaunch, exp: SharedExpect) -> (ok: bool)
    ensures
        ok ==> wg_shared_region_ok(
            l,
            exp.region_id,
            exp.require_static,
            exp.min_align as nat,
            exp.min_bytes as nat,
            exp.max_bytes as nat,
        ),
{
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            0 <= i <= l.shared_regions@.len(),
        decreases l.shared_regions@.len() - i,
    {
        let d = &l.shared_regions[i];
        if d.region_id == exp.region_id {
            if exp.require_static && d.is_extern {
                return false;
            }
            if d.align_bytes < exp.min_align {
                return false;
            }
            let rb: u64 = if d.is_extern {
                l.dynamic_smem_bytes as u64
            } else {
                match (d.elem_bytes as u64).checked_mul(d.count as u64) {
                    Some(v) => v,
                    None => return false,
                }
            };
            if rb >= exp.min_bytes && rb <= exp.max_bytes {
                proof {
                    assert(placement::names(l.shared_regions@, exp.region_id, i as int));
                    assert(placement::region_bytes(l, l.shared_regions@[i as int]) == rb as nat);
                }
                return true;
            }
            return false;
        }
        i += 1;
    }
    false
}

/// Verify `wg_tensor_map_2d_ok`.
pub(super) fn exec_check_tensor_map_2d(l: &CoreLaunch, exp: TmaMapExpect) -> (ok: bool)
    ensures
        ok ==> wg_tensor_map_2d_ok(
            l,
            exp.map_id,
            exp.param_id,
            exp.buf_id,
            exp.box0,
            exp.box1,
            exp.swizzle,
        ),
{
    if (exp.map_id as usize) >= l.tensor_maps.len() || (exp.param_id as usize) >= l.params.len() {
        return false;
    }
    let prm = &l.params[exp.param_id as usize];
    if prm.param_id != exp.param_id {
        return false;
    }
    match prm.kind {
        CoreParamKind::TensorMap { map_id } if map_id == exp.map_id => {},
        _ => return false,
    }
    let m = &l.tensor_maps[exp.map_id as usize];
    if m.map_id != exp.map_id || m.buf_id != exp.buf_id || !swizzle_eq(m.swizzle, exp.swizzle) {
        return false;
    }
    if m.box_dims.len() != 2 || m.elem_strides.len() != 2 {
        return false;
    }
    if m.box_dims[0] != exp.box0 || m.box_dims[1] != exp.box1 || m.elem_strides[0] != 1
        || m.elem_strides[1] != 1 {
        return false;
    }
    proof {
        assert(m.box_dims@ =~= seq![exp.box0, exp.box1]);
        assert(m.elem_strides@ =~= seq![1u32, 1u32]);
    }
    true
}

} // verus!
