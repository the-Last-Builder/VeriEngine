//! Symbolic environment, semantic soundness contract, 64-bit/pred/f32 steppers,
//! unified `step_sym_inst`, and `cta_step_single_thread` lifting lemma.
use super::sym_arith::*;
use super::sym_step_u32::step_sym_u32_alu;
use super::sym_val::*;
use crate::model_proofs::operational_bounds::*;
use crate::tiled::contraction_eval::DimSource;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CmpOp, CoreLaunch, CoreParamKind, SwizzleKind};
use verikernel_model::machine::*;
use verikernel_model::operational::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::rounding::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Static dimensions, layout, and scale parameters shared across a contraction pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SymEnv {
    pub num_threads: u32,
    pub batch_dim: Option<(GridAxis, DimSource)>,
    pub m_dim: DimSource,
    pub n_dim: DimSource,
    pub k_dim: DimSource,
    pub m_axis: GridAxis,
    pub n_axis: GridAxis,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub out_buf: u32,
    pub out_elem_bytes: u32,
    pub ring_stages: u32,
    pub full_region: u32,
    pub empty_region: u32,
    pub arena_region: u32,
    pub slot_stride: u32,
    pub scale_bits: Option<u32>,
}

impl SymEnv {
    pub open spec fn valid_at(
        &self,
        s: &OpSpec,
        l: &CoreLaunch,
        inp: &InputState,
        place: Placement,
        ctx: ThreadContext,
        ec: SymEvalCtx,
    ) -> bool {
        let m = self.m_dim.eval(inp);
        let n = self.n_dim.eval(inp);
        let k = self.k_dim.eval(inp);
        let b = match self.batch_dim {
            None => 1int,
            Some((_, bd)) => bd.eval(inp),
        };
        &&& parameters_valid(s, l)
        &&& placement::general_admissible(l, place)
        &&& 32 <= self.num_threads <= 128 && self.num_threads % 32 == 0
        &&& (ctx.coords.tid_x as int) < (self.num_threads as int)
        &&& (ctx.coords.lane_id as int) == (ctx.coords.tid_x as int) % 32
        &&& self.tile_m > 0 && self.tile_n > 0 && self.tile_k >= 16
        &&& self.ring_stages >= 2
        &&& ec.stages == self.ring_stages as nat
        &&& ec.tile_k == self.tile_k as nat
        &&& ec.k_limit == k as nat
        &&& ec.iter * ec.tile_k <= ec.k_limit
        &&& (ec.k_limit as int) + (self.tile_k as int) < 4294967296
        &&& (self.out_elem_bytes == 2 || self.out_elem_bytes == 4)
        &&& (self.m_dim is Sym || self.n_dim is Sym || self.k_dim is Sym
            || matches!(self.batch_dim, Some((_, DimSource::Sym { .. }))) ==> s.domain.dims@.len()
            > 0)
        &&& 1 <= b && 1 <= m && 1 <= n && 1 <= k < 2147483648
        &&& b * m * n * (self.out_elem_bytes as int) < 4294967296
        &&& 0 <= self.m_axis.eval(ctx) && (self.m_axis.eval(ctx) + 1) * (self.tile_m as int) <= m
        &&& 0 <= self.n_axis.eval(ctx) && (self.n_axis.eval(ctx) + 1) * (self.tile_n as int) <= n
        &&& match self.batch_dim {
            None => true,
            Some((ba, _)) => 0 <= ba.eval(ctx) < b,
        }
        &&& ctx.params_u64.dom().contains(self.out_buf)
        &&& (ctx.params_u64[self.out_buf] as int) + b * m * n * (self.out_elem_bytes as int)
            <= 18446744073709551616
        &&& (forall|i: int|
            0 <= i < l.params@.len() ==> match #[trigger] l.params@[i].kind {
                CoreParamKind::Ptr { buf_id } => ctx.params_u64.dom().contains(buf_id),
                CoreParamKind::ScalarDim { dim_id } => ctx.params_u32.dom().contains(i as u32) && (
                ctx.params_u32[i as u32] as int) == scalar_dim_param_value(s, inp, dim_id),
                CoreParamKind::TensorMap { .. } => ctx.params_u64.dom().contains(i as u32),
                CoreParamKind::PeerPtrTable { .. } => false,
            })
        &&& (forall|rid: u32|
            match #[trigger] placement::general_binding(l, place, rid) {
                Some(r) => (r.base as int) + (r.bytes as int) <= 4294967296,
                None => true,
            })
        &&& match placement::general_binding(l, place, self.full_region) {
            Some(r) => (self.ring_stages as int) * 8 <= (r.bytes as int),
            None => false,
        }
        &&& match placement::general_binding(l, place, self.empty_region) {
            Some(r) => (self.ring_stages as int) * 8 <= (r.bytes as int),
            None => false,
        }
        &&& match placement::general_binding(l, place, self.arena_region) {
            Some(r) => (r.base as int) % 128 == 0 && (self.slot_stride as int) % 128 == 0 && (
            self.ring_stages as int) * (self.slot_stride as int) <= (r.bytes as int) && (
            r.bytes as int) <= 1048576,
            None => false,
        }
        &&& match self.scale_bits {
            None => true,
            Some(sb) => ec.scale_bits == sb as int && Storage::F32.finite(sb as int)
                && ec.scaled_words.len() == ec.acc_words.len() && ec.scaled_ideals.len()
                == ec.acc_ideals.len() && (forall|i: int|
                0 <= i < ec.acc_words.len() ==> {
                    let w = #[trigger] ec.acc_words[i];
                    let y = ec.scaled_words[i];
                    &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
                    &&& 0 <= y < 4294967296 && Storage::F32.finite(y)
                    &&& mul_rn_f32(ctx.target_arch, w, sb as int) == ScalarResult::Finite(set![y])
                    &&& ec.scaled_ideals[i] == ec.acc_ideals[i].mul(
                        Cut::point(Storage::F32.decode(sb as int)),
                    )
                }),
        }
    }
}

pub open spec fn row_in_tile_spec(env: SymEnv, r: ThreadRowSpec) -> bool {
    let max_warp = (env.num_threads / 32) - 1;
    &&& r.axis == env.m_axis
    &&& r.tile == env.tile_m
    &&& (max_warp as int) * (r.warp_mul as int) + (if r.use_quad {
        7int
    } else {
        0int
    }) + (r.extra_row as int) < (env.tile_m as int)
}

pub open spec fn col_in_tile_spec(env: SymEnv, c: ThreadColSpec) -> bool {
    &&& c.axis == env.n_axis
    &&& c.tile == env.tile_n
    &&& (if c.use_pair {
        6int
    } else {
        0int
    }) + (c.extra_col as int) < (env.tile_n as int)
}

pub open spec fn flat_out_in_bounds_spec(env: SymEnv, fo: FlatOutSpec) -> bool {
    &&& fo.m_dim == env.m_dim
    &&& fo.n_dim == env.n_dim
    &&& row_in_tile_spec(env, fo.row)
    &&& col_in_tile_spec(env, fo.col)
    &&& match (fo.batch_axis, env.batch_dim) {
        (None, None) => true,
        (Some(ba), Some((eba, _))) => ba == eba,
        _ => false,
    }
}

pub fn eq_axis(a: GridAxis, b: GridAxis) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (GridAxis::X, GridAxis::X) | (GridAxis::Y, GridAxis::Y) | (GridAxis::Z, GridAxis::Z)
    )
}

pub fn eq_dim_source(a: DimSource, b: DimSource) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (DimSource::Const(x), DimSource::Const(y)) => x == y,
        (
            DimSource::Sym { dim_id: d1, min: mn1, max: mx1, multiple_of: m1 },
            DimSource::Sym { dim_id: d2, min: mn2, max: mx2, multiple_of: m2 },
        ) => d1 == d2 && mn1 == mn2 && mx1 == mx2 && m1 == m2,
        _ => false,
    }
}

pub fn eq_local_mat_row(a: LocalMatRow, b: LocalMatRow) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (LocalMatRow::Lane16, LocalMatRow::Lane16) | (LocalMatRow::Lane8, LocalMatRow::Lane8)
    )
}

pub fn check_row_in_tile(env: &SymEnv, r: ThreadRowSpec) -> (ok: bool)
    ensures
        ok == (env.num_threads >= 32 && env.num_threads <= 1024 && r.warp_mul <= 64
            && row_in_tile_spec(*env, r)),
{
    if env.num_threads < 32 || env.num_threads > 1024 || r.warp_mul > 64 {
        return false;
    }
    let max_warp: u64 = ((env.num_threads / 32) - 1) as u64;
    let quad_max: u64 = if r.use_quad {
        7
    } else {
        0
    };
    assert(max_warp <= 32 && (r.warp_mul as u64) <= 64);
    assert((max_warp as int) * (r.warp_mul as int) <= 2048) by (nonlinear_arith)
        requires
            0 <= max_warp <= 32,
            0 <= r.warp_mul <= 64,
    ;
    let prod: u64 = max_warp * (r.warp_mul as u64);
    let sum: u64 = prod + quad_max + (r.extra_row as u64);
    eq_axis(r.axis, env.m_axis) && r.tile == env.tile_m && sum < (env.tile_m as u64)
}

pub fn check_col_in_tile(env: &SymEnv, c: ThreadColSpec) -> (ok: bool)
    ensures
        ok == col_in_tile_spec(*env, c),
{
    let pair_max: u64 = if c.use_pair {
        6
    } else {
        0
    };
    eq_axis(c.axis, env.n_axis) && c.tile == env.tile_n && pair_max + (c.extra_col as u64) < (
    env.tile_n as u64)
}

pub fn check_flat_out_in_bounds(env: &SymEnv, fo: FlatOutSpec) -> (ok: bool)
    ensures
        ok == (env.num_threads >= 32 && env.num_threads <= 1024 && fo.row.warp_mul <= 64
            && flat_out_in_bounds_spec(*env, fo)),
{
    let batch_ok = match (fo.batch_axis, env.batch_dim) {
        (None, None) => true,
        (Some(ba), Some((eba, _))) => eq_axis(ba, eba),
        _ => false,
    };
    eq_dim_source(fo.m_dim, env.m_dim) && eq_dim_source(fo.n_dim, env.n_dim) && batch_ok
        && check_row_in_tile(env, fo.row) && check_col_in_tile(env, fo.col)
}

pub open spec fn dim_matches_sym_u32_spec(v: SymU32, d: DimSource) -> bool {
    match d {
        DimSource::Const(c) => match v {
            SymU32::Const(x) => (x as u64) == c,
            _ => false,
        },
        DimSource::Sym { dim_id, .. } => v == SymU32::Dim(dim_id),
    }
}

pub fn read_u32_sym(st: &SymRegFile, op: U32Operand) -> (out: Option<SymU32>)
    ensures
        match op {
            U32Operand::Imm { val } => out == Some(SymU32::Const(val)),
            U32Operand::Reg { reg } => if (reg.id as int) < st.r@.len() {
                out == Some(st.r@[reg.id as int])
            } else {
                out is None
            },
        },
{
    match op {
        U32Operand::Imm { val } => Some(SymU32::Const(val)),
        U32Operand::Reg { reg } => if (reg.id as usize) < st.r.len() {
            Some(st.r[reg.id as usize])
        } else {
            None
        },
    }
}

pub fn sym_matches_dim(v: SymU32, d: DimSource) -> (ok: bool)
    ensures
        ok == dim_matches_sym_u32_spec(v, d),
{
    match (v, d) {
        (SymU32::Const(x), DimSource::Const(c)) => (x as u64) == c,
        (SymU32::Dim(did), DimSource::Sym { dim_id, .. }) => did == dim_id,
        _ => false,
    }
}

/// Pure single-thread step contract carried out of `step_sym_inst` into `cta_*`.
pub open spec fn pure_step_valid(
    l: &CoreLaunch,
    env: SymEnv,
    pre_sym: SymRegFile,
    inst: KernelInst,
    post_sym: SymRegFile,
) -> bool {
    &&& post_sym.r@.len() == pre_sym.r@.len()
    &&& post_sym.rd@.len() == pre_sym.rd@.len()
    &&& post_sym.p@.len() == pre_sym.p@.len()
    &&& post_sym.f@.len() == pre_sym.f@.len()
    &&& !line_in_scope(FlatPtxLine::Inst { inst }, CollectiveScope::Block)
    &&& !line_in_scope(FlatPtxLine::Inst { inst }, CollectiveScope::Warp)
    &&& !line_in_scope(FlatPtxLine::Inst { inst }, CollectiveScope::Warpgroup)
    &&& !(inst is BulkWaitGroup)
    &&& !(inst is StGlobalF32 || inst is StGlobalF32AsBf16 || inst is LdGlobalF32
        || inst is LdGlobalBf16ToF32 || inst is TmaLoadG2S || inst is TmaStoreS2G
        || inst is BulkCommitGroup || inst is MbarrierInit || inst is MbarrierArrive
        || inst is MbarrierArriveExpectTx || inst is MbarrierWaitParity
        || inst is FenceMbarrierInitReleaseCluster || inst is FenceProxyAsyncSharedCta
        || inst is CvtRnBf16x2F32)
    &&& (forall|id: u32| #[trigger]
        inst_touches_f(inst, id) ==> (inst is MovF32 || inst is MulRnF32))
    &&& match inst {
        KernelInst::MulRnF32 { lhs_f, .. } => (lhs_f.id as int) < pre_sym.f@.len()
            && match pre_sym.f@[lhs_f.id as int] {
            SymF32::Acc(idx) => (idx as int) * (env.num_threads as int) < (env.tile_m as int) * (
            env.tile_n as int),
            _ => false,
        },
        _ => true,
    }
    &&& forall|
        s: OpSpec,
        inp: InputState,
        place: Placement,
        ctx: ThreadContext,
        ec: SymEvalCtx,
        th: ThreadState,
        iv: IdealValues,
    |
        #![trigger env.valid_at(&s, l, &inp, place, ctx, ec), pre_sym.agrees(&s, l, &inp, place, ctx, ec, th, iv)]
        env.valid_at(&s, l, &inp, place, ctx, ec) && pre_sym.agrees(
            &s,
            l,
            &inp,
            place,
            ctx,
            ec,
            th,
            iv,
        ) && (match inst {
            KernelInst::MulRnF32 { lhs_f, .. } => (lhs_f.id as int) < pre_sym.f@.len()
                && match pre_sym.f@[lhs_f.id as int] {
                SymF32::Acc(idx) => (idx as int) < ec.acc_words.len() && (idx as int)
                    < ec.acc_ideals.len(),
                _ => false,
            },
            _ => true,
        }) ==> match inst {
            KernelInst::SmemBase { dst_r, region_id } => match placement::general_binding(
                l,
                place,
                region_id,
            ) {
                Some(r) => (dst_r.id as int) < th.r.len() && post_sym.agrees(
                    &s,
                    l,
                    &inp,
                    place,
                    ctx,
                    ec,
                    spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1),
                    iv,
                ),
                None => false,
            },
            KernelInst::LoadParamTensorMap { dst_rd, param_id } => ctx.params_u64.dom().contains(
                param_id,
            ) && (dst_rd.id as int) < th.rd.len() && post_sym.agrees(
                &s,
                l,
                &inp,
                place,
                ctx,
                ec,
                spec_with_pc(
                    spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                    th.pc + 1,
                ),
                iv,
            ),
            _ => match spec_exec_inst(inst, ctx, th) {
                Ok(next_th) => match ideal_transfer(inst, th, iv) {
                    Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc && next_iv.words
                        == iv.words && post_sym.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        spec_with_pc(next_th, th.pc + 1),
                        next_iv,
                    ),
                    None => false,
                },
                Err(_) => false,
            },
        }
}

pub proof fn lemma_row_eval_bounded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    env: SymEnv,
    r: ThreadRowSpec,
)
    requires
        env.valid_at(s, l, inp, place, ctx, ec),
        row_in_tile_spec(env, r),
    ensures
        0 <= r.eval(ctx) < env.m_dim.eval(inp),
{
    let warp = (ctx.coords.tid_x as int) / 32;
    let max_warp = (env.num_threads / 32) - 1;
    assert(0 <= warp <= max_warp);
    assert(warp * (r.warp_mul as int) <= (max_warp as int) * (r.warp_mul as int))
        by (nonlinear_arith)
        requires
            0 <= warp <= max_warp,
            r.warp_mul >= 0,
    ;
    assert((r.axis.eval(ctx) + 1) * (r.tile as int) == r.axis.eval(ctx) * (r.tile as int) + (
    r.tile as int)) by (nonlinear_arith);
    assert(r.axis.eval(ctx) * (r.tile as int) + (env.tile_m as int) <= env.m_dim.eval(inp));
}

pub proof fn lemma_col_eval_bounded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    env: SymEnv,
    c: ThreadColSpec,
)
    requires
        env.valid_at(s, l, inp, place, ctx, ec),
        col_in_tile_spec(env, c),
    ensures
        0 <= c.eval(ctx) < env.n_dim.eval(inp),
{
    assert((c.axis.eval(ctx) + 1) * (c.tile as int) == c.axis.eval(ctx) * (c.tile as int) + (
    c.tile as int)) by (nonlinear_arith);
    assert(c.axis.eval(ctx) * (c.tile as int) + (env.tile_n as int) <= env.n_dim.eval(inp));
}

pub proof fn lemma_flat_out_eval_bounded(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    env: SymEnv,
    fo: FlatOutSpec,
)
    requires
        env.valid_at(s, l, inp, place, ctx, ec),
        flat_out_in_bounds_spec(env, fo),
    ensures
        ({
            let b = match env.batch_dim {
                None => 1int,
                Some((_, bd)) => bd.eval(inp),
            };
            0 <= fo.eval(inp, ctx) < b * env.m_dim.eval(inp) * env.n_dim.eval(inp)
        }),
{
    lemma_row_eval_bounded(s, l, inp, place, ctx, ec, env, fo.row);
    lemma_col_eval_bounded(s, l, inp, place, ctx, ec, env, fo.col);
    let m = env.m_dim.eval(inp);
    let n = env.n_dim.eval(inp);
    let b = match env.batch_dim {
        None => 1int,
        Some((_, bd)) => bd.eval(inp),
    };
    assert(0 <= fo.eval(inp, ctx) < b * m * n) by (nonlinear_arith)
        requires
            0 <= fo.row.eval(ctx) < m,
            0 <= fo.col.eval(ctx) < n,
            1 <= b,
            match fo.batch_axis {
                None => fo.eval(inp, ctx) == fo.row.eval(ctx) * n + fo.col.eval(ctx),
                Some(ba) => 0 <= ba.eval(ctx) < b && fo.eval(inp, ctx) == (ba.eval(ctx) * m
                    + fo.row.eval(ctx)) * n + fo.col.eval(ctx),
            },
    ;
}

/// Step 64-bit parameter loads, descriptor conversion, and OR-encoding.
pub fn step_u64_load_desc(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            if (dst_rd.id as usize) >= st.rd.len() || (param_id as usize) >= l.params.len() {
                return None;
            }
            let buf_id = match l.params[param_id as usize].kind {
                CoreParamKind::Ptr { buf_id } => buf_id,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.rd.set(dst_rd.id as usize, SymU64::PtrBuf(buf_id));
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    reveal(parameters_valid);
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let _ = l.params@[param_id as int];
                    lemma_agrees_update_rd(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_rd.id,
                        ctx.params_u64[buf_id] as int,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            if (dst_rd.id as usize) >= st.rd.len() || (param_id as usize) >= l.params.len() {
                return None;
            }
            let map_id = match l.params[param_id as usize].kind {
                CoreParamKind::TensorMap { map_id } => map_id,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.rd.set(dst_rd.id as usize, SymU64::TmaDesc { param_id, map_id });
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies ctx.params_u64.dom().contains(param_id) && (dst_rd.id as int)
                    < th.rd.len() && next.agrees(
                    &s,
                    l,
                    &inp,
                    place,
                    ctx,
                    ec,
                    spec_with_pc(
                        spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                        th.pc + 1,
                    ),
                    iv,
                ) by {
                    reveal(parameters_valid);
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let _ = l.params@[param_id as int];
                    lemma_agrees_update_rd(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_rd.id,
                        ctx.params_u64[param_id] as int,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

pub fn step_u64_cvt_or(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            if (dst_rd.id as usize) >= st.rd.len() || (src_r.id as usize) >= st.r.len() {
                return None;
            }
            let (region, slot_stride, tile_off) = match st.r[src_r.id as usize] {
                SymU32::GmmaLo14 { region, slot_stride, const_off } if region
                    == env.arena_region => { (region, slot_stride, const_off) },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.rd.set(dst_rd.id as usize, SymU64::GmmaWideLo14 { region, slot_stride, tile_off });
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let _ = placement::general_binding(l, place, region);
                    match eval_sym_u32(&s, l, &inp, place, ctx, ec, st.r@[src_r.id as int]) {
                        Some(sv) => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, src_r, sv);
                            lemma_small_mod(sv as nat, 18446744073709551616nat);
                            lemma_agrees_update_rd(
                                st,
                                &next,
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                                dst_rd.id,
                                sv,
                                th.pc + 1,
                            );
                        },
                        None => {},
                    }
                }
            }
            Some(next)
        },
        _ => None,
    }
}

proof fn lemma_step_u64_or_one(
    st: &SymRegFile,
    next: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    env: SymEnv,
    th: ThreadState,
    iv: IdealValues,
    dst_rd: Reg64,
    src_rd: Reg64,
    imm64: u64,
    region: u32,
    slot_stride: u32,
    tile_off: u32,
    sw: SwizzleKind,
)
    requires
        env.valid_at(s, l, inp, place, ctx, ec),
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (dst_rd.id as int) < st.rd@.len(),
        (src_rd.id as int) < st.rd@.len(),
        st.rd@[src_rd.id as int] == (SymU64::GmmaWideLo14 { region, slot_stride, tile_off }),
        region == env.arena_region && slot_stride == env.slot_stride && tile_off % 128 == 0
            && tile_off < env.slot_stride,
        sw is Xor32B || sw is Xor64B || sw is Xor128B,
        imm64 == wgmma_desc_upper_imm(sw),
        next.r@ == st.r@ && next.p@ == st.p@ && next.f@ == st.f@,
        next.rd@ == st.rd@.update(
            dst_rd.id as int,
            SymU64::GmmaDesc { region, slot_stride, tile_off, sub_off: 0, swizzle: sw },
        ),
    ensures
        ({
            let inst = KernelInst::OrB64Imm { dst_rd, src_rd, imm64 };
            match spec_exec_inst(inst, ctx, th) {
                Ok(next_th) => match ideal_transfer(inst, th, iv) {
                    Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc && next_iv.words
                        == iv.words && next.agrees(
                        s,
                        l,
                        inp,
                        place,
                        ctx,
                        ec,
                        spec_with_pc(next_th, th.pc + 1),
                        next_iv,
                    ),
                    None => false,
                },
                Err(_) => false,
            }
        }),
{
    hide(pure_step_valid);
    hide(eval_sym_u32);
    hide(eval_sym_pred);
    hide(eval_sym_f32);
    hide(spec_exec_inst);
    hide(spec_or_low);
    lemma_agrees_shapes(st, s, l, inp, place, ctx, ec, th, iv);
    let _ = placement::general_binding(l, place, region);
    let slot = (ec.iter % ec.stages) as int;
    lemma_mod_bound(ec.iter as int, ec.stages as int);
    let base = region_base_addr(l, place, region)->Some_0;
    let addr = base + slot * (slot_stride as int) + (tile_off as int);
    assert(slot * (slot_stride as int) + (tile_off as int) < (env.ring_stages as int) * (
    slot_stride as int)) by (nonlinear_arith)
        requires
            0 <= slot < env.ring_stages as int,
            0 <= tile_off < slot_stride,
    ;
    let qs = (slot_stride as int) / 128;
    assert(slot_stride as int == qs * 128);
    assert(slot * (slot_stride as int) == (slot * qs) * 128) by (nonlinear_arith)
        requires
            slot_stride as int == qs * 128,
    ;
    lemma_mod_multiples_basic(slot * qs, 128);
    assert(addr % 16 == 0);
    let sv = eval_sym_u64(l, inp, place, ctx, ec, st.rd@[src_rd.id as int])->Some_0;
    lemma_agrees_rd(st, s, l, inp, place, ctx, ec, th, iv, src_rd, sv);
    assert(sv == (addr % 262144) / 16);
    lemma_exec_or_b64_imm(ctx, th, dst_rd, src_rd, sv as u64, imm64);
    lemma_or_b64(sv as u64, imm64);
    lemma_gmma_desc_or(addr, sw);
    let out_v = eval_sym_u64(l, inp, place, ctx, ec, next.rd@[dst_rd.id as int])->Some_0;
    assert(out_v == ((sv as u64) | imm64) as int);
    lemma_agrees_update_rd(
        st,
        next,
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        th,
        iv,
        dst_rd.id,
        out_v,
        th.pc + 1,
    );
}

pub fn step_u64_or(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            if (dst_rd.id as usize) >= st.rd.len() || (src_rd.id as usize) >= st.rd.len() {
                return None;
            }
            let (region, slot_stride, tile_off) = match st.rd[src_rd.id as usize] {
                SymU64::GmmaWideLo14 { region, slot_stride, tile_off } if region == env.arena_region
                    && slot_stride == env.slot_stride && tile_off % 128 == 0 && tile_off
                    < env.slot_stride => (region, slot_stride, tile_off),
                _ => return None,
            };
            let sw = if imm64 == ((1u64 << 16) | (16u64 << 32) | (3u64 << 62)) {
                SwizzleKind::Xor32B
            } else if imm64 == ((1u64 << 16) | (32u64 << 32) | (2u64 << 62)) {
                SwizzleKind::Xor64B
            } else if imm64 == ((1u64 << 16) | (64u64 << 32) | (1u64 << 62)) {
                SwizzleKind::Xor128B
            } else {
                return None;
            };
            let mut next = st.clone_file();
            next.rd.set(
                dst_rd.id as usize,
                SymU64::GmmaDesc { region, slot_stride, tile_off, sub_off: 0, swizzle: sw },
            );
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_step_u64_or_one(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        *env,
                        th,
                        iv,
                        dst_rd,
                        src_rd,
                        imm64,
                        region,
                        slot_stride,
                        tile_off,
                        sw,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Step 64-bit descriptor offset, wide byte-stride, and global address addition.
pub fn step_u64_addr(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            if (dst_rd.id as usize) >= st.rd.len() || (lhs_rd.id as usize) >= st.rd.len() {
                return None;
            }
            match st.rd[lhs_rd.id as usize] {
                SymU64::GmmaDesc { region, slot_stride, tile_off, sub_off, swizzle } if region
                    == env.arena_region && slot_stride == env.slot_stride && tile_off % 128 == 0
                    && matches!(
                        swizzle,
                        SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B
                    )
                    && sub_off % 16 == 0 && imm64 <= 8 && (sub_off as u64) + 16 * imm64 < 128 && (
                tile_off as u64) + (sub_off as u64) + 16 * imm64 < (env.slot_stride as u64) => {
                    let mut next = st.clone_file();
                    next.rd.set(
                        dst_rd.id as usize,
                        SymU64::GmmaDesc {
                            region,
                            slot_stride,
                            tile_off,
                            sub_off: sub_off + (16 * imm64) as u32,
                            swizzle,
                        },
                    );
                    proof {
                        assert forall|
                            s: OpSpec,
                            inp: InputState,
                            place: Placement,
                            ctx: ThreadContext,
                            ec: SymEvalCtx,
                            th: ThreadState,
                            iv: IdealValues,
                        |
                            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                            ) implies match spec_exec_inst(*inst, ctx, th) {
                            Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                                Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                                    && next_iv.words == iv.words && next.agrees(
                                    &s,
                                    l,
                                    &inp,
                                    place,
                                    ctx,
                                    ec,
                                    spec_with_pc(next_th, th.pc + 1),
                                    next_iv,
                                ),
                                None => false,
                            },
                            Err(_) => false,
                        } by {
                            lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                            let _ = placement::general_binding(l, place, region);
                            let slot = (ec.iter % ec.stages) as int;
                            lemma_mod_bound(ec.iter as int, ec.stages as int);
                            let base = region_base_addr(l, place, region)->Some_0;
                            let tile_addr = base + slot * (slot_stride as int) + (tile_off as int);
                            assert(slot * (slot_stride as int) + (tile_off as int) + (
                            sub_off as int) + 16 * (imm64 as int) < (env.ring_stages as int) * (
                            slot_stride as int)) by (nonlinear_arith)
                                requires
                                    0 <= slot < env.ring_stages as int,
                                    0 <= (tile_off as int) + (sub_off as int) + 16 * (imm64 as int)
                                        < slot_stride as int,
                            ;
                            assert(tile_addr % 128 == 0) by {
                                let qs = (slot_stride as int) / 128;
                                assert(slot_stride as int == qs * 128);
                                assert(slot * (slot_stride as int) == (slot * qs) * 128)
                                    by (nonlinear_arith)
                                    requires
                                        slot_stride as int == qs * 128,
                                ;
                                lemma_mod_multiples_basic(slot * qs, 128);
                                assert((slot * (slot_stride as int)) % 128 == 0);
                            }
                            let sv = eval_sym_u64(
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                st.rd@[lhs_rd.id as int],
                            )->Some_0;
                            lemma_agrees_rd(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_rd, sv);
                            lemma_gmma_desc_add_offset(tile_addr, sub_off as int, imm64, swizzle);
                            let out_v = eval_sym_u64(
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                next.rd@[dst_rd.id as int],
                            )->Some_0;
                            lemma_agrees_update_rd(
                                st,
                                &next,
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                                dst_rd.id,
                                out_v,
                                th.pc + 1,
                            );
                        }
                    }
                    Some(next)
                },
                _ => None,
            }
        },
        _ => None,
    }
}

pub fn step_u64_mul_wide(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            if (dst_rd.id as usize) >= st.rd.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let fo = match st.r[lhs_r.id as usize] {
                SymU32::FlatOut(fo) if check_flat_out_in_bounds(env, fo) => fo,
                _ => return None,
            };
            let eb = match read_u32_sym(st, rhs_u32) {
                Some(SymU32::Const(c)) if c == env.out_elem_bytes => c,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.rd.set(dst_rd.id as usize, SymU64::WideBytes { elem: fo, elem_bytes: eb });
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        st.r@[lhs_r.id as int],
                    )->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, eb as int);
                        },
                    }
                    lemma_flat_out_eval_bounded(&s, l, &inp, place, ctx, ec, *env, fo);
                    let b = match env.batch_dim {
                        None => 1int,
                        Some((_, bd)) => bd.eval(&inp),
                    };
                    let out_v = fo.eval(&inp, ctx) * (eb as int);
                    assert(0 <= out_v < 4294967296) by (nonlinear_arith)
                        requires
                            0 <= fo.eval(&inp, ctx) < b * env.m_dim.eval(&inp) * env.n_dim.eval(
                                &inp,
                            ),
                            out_v == fo.eval(&inp, ctx) * (eb as int),
                            b * env.m_dim.eval(&inp) * env.n_dim.eval(&inp) * (eb as int)
                                < 4294967296,
                    ;
                    lemma_small_mod(out_v as nat, 18446744073709551616nat);
                    lemma_agrees_update_rd(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_rd.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

pub fn step_u64_add(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            if (dst_rd.id as usize) >= st.rd.len() || (lhs_rd.id as usize) >= st.rd.len() || (
            rhs_rd.id as usize) >= st.rd.len() {
                return None;
            }
            let pair = match (st.rd[lhs_rd.id as usize], st.rd[rhs_rd.id as usize]) {
                (SymU64::PtrBuf(bid), SymU64::WideBytes { elem, elem_bytes }) if bid == env.out_buf
                    && elem_bytes == env.out_elem_bytes && check_flat_out_in_bounds(env, elem) => {
                    Some((bid, elem, elem_bytes))
                },
                (SymU64::WideBytes { elem, elem_bytes }, SymU64::PtrBuf(bid)) if bid == env.out_buf
                    && elem_bytes == env.out_elem_bytes && check_flat_out_in_bounds(env, elem) => {
                    Some((bid, elem, elem_bytes))
                },
                _ => None,
            };
            let (bid, elem, elem_bytes) = match pair {
                Some(x) => x,
                None => return None,
            };
            let mut next = st.clone_file();
            next.rd.set(
                dst_rd.id as usize,
                SymU64::GlobalOutAddr { buf_id: bid, elem, elem_bytes, extra_bytes: 0 },
            );
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u64(
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        st.rd@[lhs_rd.id as int],
                    )->Some_0;
                    let rval = eval_sym_u64(
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        st.rd@[rhs_rd.id as int],
                    )->Some_0;
                    lemma_agrees_rd(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_rd, lval);
                    lemma_agrees_rd(st, &s, l, &inp, place, ctx, ec, th, iv, rhs_rd, rval);
                    lemma_flat_out_eval_bounded(&s, l, &inp, place, ctx, ec, *env, elem);
                    let b = match env.batch_dim {
                        None => 1int,
                        Some((_, bd)) => bd.eval(&inp),
                    };
                    assert(elem.eval(&inp, ctx) * (elem_bytes as int) < b * env.m_dim.eval(&inp)
                        * env.n_dim.eval(&inp) * (elem_bytes as int)) by (nonlinear_arith)
                        requires
                            0 <= elem.eval(&inp, ctx) < b * env.m_dim.eval(&inp) * env.n_dim.eval(
                                &inp,
                            ),
                            elem_bytes >= 2,
                    ;
                    let out_v = (ctx.params_u64[bid] as int) + elem.eval(&inp, ctx) * (
                    elem_bytes as int);
                    lemma_small_mod(out_v as nat, 18446744073709551616nat);
                    lemma_agrees_update_rd(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_rd.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Step a 64-bit register instruction with inline soundness proof.
pub fn step_sym_u64_alu(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    if let Some(next) = step_u64_load_desc(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u64_cvt_or(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u64_or(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u64_addr(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u64_mul_wide(st, inst, l, env) {
        return Some(next);
    }
    step_u64_add(st, inst, l, env)
}

/// Step a predicate comparison instruction with inline soundness proof.
pub fn step_sym_pred(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            if (dst_p.id as usize) >= st.p.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let psym = match (op, lv, rv) {
                (CmpOp::Eq, SymU32::TidX, SymU32::Const(0)) => SymPred::TidIsZero,
                (CmpOp::Lt, SymU32::LoopK, rhs) if sym_matches_dim(rhs, env.k_dim) => {
                    SymPred::LoopCond
                },
                (CmpOp::Eq, SymU32::RingSlotPlus1, SymU32::Const(stgs)) if stgs
                    == env.ring_stages => SymPred::RingWrap,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.p.set(dst_p.id as usize, psym);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let b = eval_sym_pred(ctx, ec, psym)->Some_0;
                    lemma_agrees_update_p(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_p.id,
                        b,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Step a scalar F32 zero-init with inline soundness proof.
pub fn step_f32_mov(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            if (dst_f.id as usize) >= st.f.len() || st.f.len() > 4096 {
                return None;
            }
            match src_f32 {
                F32Operand::Bits { bits: 0 } => {
                    let mut next = st.clone_file();
                    next.f.set(dst_f.id as usize, SymF32::Zero);
                    proof {
                        lemma_zero(false);
                        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real);
                        assert forall|
                            s: OpSpec,
                            inp: InputState,
                            place: Placement,
                            ctx: ThreadContext,
                            ec: SymEvalCtx,
                            th: ThreadState,
                            iv: IdealValues,
                        |
                            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                            ) implies match spec_exec_inst(*inst, ctx, th) {
                            Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                                Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                                    && next_iv.words == iv.words && next.agrees(
                                    &s,
                                    l,
                                    &inp,
                                    place,
                                    ctx,
                                    ec,
                                    spec_with_pc(next_th, th.pc + 1),
                                    next_iv,
                                ),
                                None => false,
                            },
                            Err(_) => false,
                        } by {
                            lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                            let next_th = spec_with_pc(spec_set_f(th, dst_f.id, 0), th.pc + 1);
                            let next_iv = write_ideal_reg(iv, dst_f, None);
                            assert(ideal_reg(next_th, next_iv, dst_f) == Some(Cut::point(0real)));
                            lemma_agrees_update_f(
                                st,
                                &next,
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                                next_th,
                                next_iv,
                                dst_f.id,
                                0,
                                Cut::point(0real),
                            );
                        }
                    }
                    Some(next)
                },
                _ => None,
            }
        },
        _ => None,
    }
}

/// Step a scalar F32 constant-scale instruction with inline soundness proof.
pub fn step_f32_mul(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            if (dst_f.id as usize) >= st.f.len() || (lhs_f.id as usize) >= st.f.len() || st.f.len()
                > 4096 {
                return None;
            }
            let (idx, sb) = match (st.f[lhs_f.id as usize], rhs_f32, env.scale_bits) {
                (SymF32::Acc(idx), F32Operand::Bits { bits }, Some(sb)) if bits == sb => (idx, sb),
                _ => return None,
            };
            let lhs_prod = (idx as u64).checked_mul(env.num_threads as u64)?;
            let rhs_prod = (env.tile_m as u64).checked_mul(env.tile_n as u64)?;
            if lhs_prod >= rhs_prod {
                return None;
            }
            let mut next = st.clone_file();
            next.f.set(dst_f.id as usize, SymF32::ScaledAcc { idx, factor_bits: sb });
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) && (idx as int) < ec.acc_words.len() && (idx as int)
                        < ec.acc_ideals.len() implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    reveal(spec_scalar_result);
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let w = ec.acc_words[idx as int];
                    let acc_c = ec.acc_ideals[idx as int];
                    let y = ec.scaled_words[idx as int];
                    lemma_agrees_f(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_f, w, acc_c);
                    let req = (ctx.scalar_choices)(th.scalar_ordinal);
                    assert(set![y].contains(y));
                    assert(spec_resolve_scalar(ScalarResult::Finite(set![y]), req) == Ok(y)) by {
                        let chosen = choose|x: int| set![y].contains(x);
                        assert(chosen == y);
                    }
                    assert(spec_scalar_dst(*inst) == Some(dst_f));
                    assert(spec_scalar_word(*inst, ctx, th) == Ok(y));
                    let next_th = spec_with_pc(
                        spec_set_f(
                            ThreadState { scalar_ordinal: th.scalar_ordinal + 1, ..th },
                            dst_f.id,
                            y,
                        ),
                        th.pc + 1,
                    );
                    let rhs_c = Cut::point(Storage::F32.decode(sb as int));
                    let next_iv = write_ideal_reg(iv, dst_f, Some(acc_c.mul(rhs_c)));
                    assert(ideal_transfer(*inst, th, iv) == Some(next_iv));
                    assert(ideal_reg(next_th, next_iv, dst_f) == Some(
                        ec.scaled_ideals[idx as int],
                    ));
                    lemma_agrees_update_f(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        next_th,
                        next_iv,
                        dst_f.id,
                        y,
                        ec.scaled_ideals[idx as int],
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Step a scalar F32 zero-init or constant-scale instruction with inline soundness proof.
pub fn step_sym_f32(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    if let Some(next) = step_f32_mov(st, inst, l, env) {
        return Some(next);
    }
    step_f32_mul(st, inst, l, env)
}

/// Unified executable pure single-thread symbolic step.
pub fn step_sym_inst(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    if let Some(next) = step_sym_u32_alu(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_sym_u64_alu(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_sym_pred(st, inst, l, env) {
        return Some(next);
    }
    step_sym_f32(st, inst, l, env)
}

proof fn lemma_spec_exec_preserves_other_r(
    inst: KernelInst,
    ctx: ThreadContext,
    th: ThreadState,
    next_th: ThreadState,
)
    requires
        !(inst is CvtRnBf16x2F32),
        spec_exec_inst(inst, ctx, th) == Ok(next_th),
    ensures
        forall|rid: u32|
            (rid as int) < th.r.len() && inst_dst_r(inst) != Some(rid) ==> next_th.r[rid as int]
                == th.r[rid as int],
{
    assert forall|rid: u32|
        (rid as int) < th.r.len() && inst_dst_r(inst) != Some(rid) implies next_th.r[rid as int]
        == th.r[rid as int] by {
        match inst {
            KernelInst::LoadParamU32 { .. }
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
            | KernelInst::SelpU32 { .. } => {},
            _ => {},
        }
    }
}

/// Register agreement is independent of memory. On an empty memory a word
/// load faults and a successful word store necessarily changes memory.
proof fn lemma_pure_step_no_word(
    ac: SymAgreeCtx,
    env: SymEnv,
    pre: SymRegFile,
    inst: KernelInst,
    post: SymRegFile,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        env.valid_at(&ac.s, &ac.l, &ac.inp, ac.place, ac.ctx, ac.ec),
        pre.agrees(&ac.s, &ac.l, &ac.inp, ac.place, ac.ctx, ac.ec, th, iv),
        pure_step_valid(&ac.l, env, pre, inst, post),
    ensures
        word::spec_access(inst) is None,
{
    if let Some((rd, write, width)) = word::spec_access(inst) {
        let probe = ThreadState { mem: Map::empty(), ..th };
        assert(pre.agrees(&ac.s, &ac.l, &ac.inp, ac.place, ac.ctx, ac.ec, probe, iv)) by {
            reveal(SymRegFile::agrees);
        }
        assert(spec_exec_inst(inst, ac.ctx, probe) matches Ok(next) && next.mem == probe.mem);
        let addr = word::spec_address(probe, rd, width)->Ok_0;
        if write {
            assert(spec_exec_inst(inst, ac.ctx, probe)->Ok_0.mem.dom().contains(addr));
        } else {
            assert(spec_first_uninit_byte(probe.mem, addr, width) == Some(addr));
            assert(word::spec_read(probe, rd, width, 0) is Err);
        }
    }
}

/// Lift any `pure_step_valid` instruction directly to `cta_step_single_thread`
/// existence and frame preservation.
pub proof fn lemma_pure_step_cta(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    t: int,
    env: SymEnv,
    ec: SymEvalCtx,
    pre_sym: SymRegFile,
    inst: KernelInst,
    post_sym: SymRegFile,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, contexts.len()),
        0 <= t < contexts.len(),
        pre.threads[t].pc < lines.len(),
        lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst { inst }),
        env.valid_at(s, l, inp, place, contexts[t], ec),
        pre_sym.agrees(
            s,
            l,
            inp,
            place,
            contexts[t],
            ec,
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
        ),
        pure_step_valid(l, env, pre_sym, inst, post_sym),
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst),
        (ec.acc_words.len() as int) * (env.num_threads as int) == (env.tile_m as int) * (
        env.tile_n as int),
        ec.acc_ideals.len() == ec.acc_words.len(),
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, t) ==> p2 == post,
        cta_state_shapes(post, contexts.len()),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].mem == pre.threads[t].mem,
        post.threads[t].r.len() == pre.threads[t].r.len(),
        post.threads[t].rd.len() == pre.threads[t].rd.len(),
        post.threads[t].p.len() == pre.threads[t].p.len(),
        post.threads[t].f.len() == pre.threads[t].f.len(),
        post.threads[t].h.len() == pre.threads[t].h.len(),
        post_sym.agrees(
            s,
            l,
            inp,
            place,
            contexts[t],
            ec,
            post.threads[t],
            IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
        ),
        forall|u: int|
            0 <= u < contexts.len() && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u],
        post.events == pre.events,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.vclock == pre.vclock,
        post.tma_acquired == pre.tma_acquired,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        post.wgmma_seen_fence == pre.wgmma_seen_fence,
        post.wgmma_unfenced_f == mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        post.wgmma_unfenced_r == mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        forall|rid: u32|
            (rid as int) < pre.threads[t].r.len() && inst_dst_r(inst) != Some(rid)
                ==> post.threads[t].r[rid as int] == pre.threads[t].r[rid as int],
        forall|rid: u32, half: int|
            inst_dst_r(inst) != Some(rid) ==> #[trigger] post.packed_regs[t].get((rid, half))
                == pre.packed_regs[t].get((rid, half)),
        post.mma_ordinal == pre.mma_ordinal && post.wgmma_ordinal == pre.wgmma_ordinal,
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.global_ideal == pre.global_ideal,
{
    hide(word::spec_exec);
    hide(ideal_transfer);
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let ctx = contexts[t];
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    lemma_pure_step_no_word(
        SymAgreeCtx { s: *s, l: *l, inp: *inp, place, ctx, ec },
        env,
        pre_sym,
        inst,
        post_sym,
        th,
        iv,
    );
    match inst {
        KernelInst::SmemBase { dst_r, region_id } => {
            let r = placement::general_binding(l, place, region_id)->Some_0;
            let next_th = spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1);
            assert(mark_unfenced_f(pre.wgmma_unfenced_f, t, inst) =~= pre.wgmma_unfenced_f) by {
                let wg = t / 128;
                if 0 <= wg < pre.wgmma_unfenced_f.len() {
                    assert(all_u32_set().filter(|id: u32| inst_touches_f(inst, id))
                        =~= Set::empty());
                    assert(pre.wgmma_unfenced_f[wg].union(
                        all_u32_set().filter(|id: u32| inst_touches_f(inst, id)),
                    ) =~= pre.wgmma_unfenced_f[wg]);
                }
            }
            CtaState {
                threads: pre.threads.update(t, next_th),
                packed_regs: pre.packed_regs.update(
                    t,
                    clear_packed_reg(pre.packed_regs[t], dst_r.id),
                ),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                ..pre
            }
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            let next_th = spec_with_pc(
                spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                th.pc + 1,
            );
            assert(mark_unfenced_f(pre.wgmma_unfenced_f, t, inst) =~= pre.wgmma_unfenced_f
                && mark_unfenced_r(pre.wgmma_unfenced_r, t, inst) =~= pre.wgmma_unfenced_r) by {
                let wg = t / 128;
                if 0 <= wg < pre.wgmma_unfenced_f.len() {
                    assert(all_u32_set().filter(|id: u32| inst_touches_f(inst, id))
                        =~= Set::empty());
                    assert(pre.wgmma_unfenced_f[wg].union(
                        all_u32_set().filter(|id: u32| inst_touches_f(inst, id)),
                    ) =~= pre.wgmma_unfenced_f[wg]);
                }
                if 0 <= wg < pre.wgmma_unfenced_r.len() {
                    assert(all_u32_set().filter(|id: u32| inst_touches_r(inst, id))
                        =~= Set::empty());
                    assert(pre.wgmma_unfenced_r[wg].union(
                        all_u32_set().filter(|id: u32| inst_touches_r(inst, id)),
                    ) =~= pre.wgmma_unfenced_r[wg]);
                }
            }
            CtaState { threads: pre.threads.update(t, next_th), ..pre }
        },
        _ => {
            match inst {
                KernelInst::MulRnF32 { lhs_f, .. } => {
                    match pre_sym.f@[lhs_f.id as int] {
                        SymF32::Acc(idx) => {
                            assert((idx as int) < ec.acc_words.len()) by (nonlinear_arith)
                                requires
                                    (idx as int) * (env.num_threads as int) < (env.tile_m as int)
                                        * (env.tile_n as int),
                                    (ec.acc_words.len() as int) * (env.num_threads as int) == (
                                    env.tile_m as int) * (env.tile_n as int),
                                    env.num_threads >= 32,
                            ;
                        },
                        _ => {},
                    }
                },
                _ => {},
            }
            let next_th0 = spec_exec_inst(inst, ctx, th)->Ok_0;
            lemma_spec_exec_preserves_other_r(inst, ctx, th, next_th0);
            let next_th = spec_with_pc(next_th0, th.pc + 1);
            let next_iv = ideal_transfer(inst, th, iv)->Some_0;
            assert(spec_step(lines, ctx, th) == StepOutcome::Next(next_th));
            assert(spec_step_mem_event(lines, ctx, th, pre.events[t].len()) is None);
            let next_packed = match inst_dst_r(inst) {
                Some(id) => pre.packed_regs.update(t, clear_packed_reg(pre.packed_regs[t], id)),
                None => pre.packed_regs,
            };
            CtaState {
                threads: pre.threads.update(t, next_th),
                ideal_regs: pre.ideal_regs.update(t, next_iv.regs),
                packed_regs: next_packed,
                events: pre.events.update(t, pre.events[t]),
                wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                global_ideal: next_iv.words,
                ..pre
            }
        },
    }
}

} // verus!
