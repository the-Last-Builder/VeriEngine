//! Multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]` AST matcher,
//! sort well-formedness, and `weighted::Samples::fold` evaluation equivalence
//! proof (symbolic or constant `S`, arbitrary `batch_dims`, `G >= 1`,
//! `Causal | Full | SlidingWindow`, and `Bf16 | F32` output).
use super::spec_eval::*;
use super::spec_flat::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::{ring, *};
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{BinaryOp, Expr, Extent, OpSpec, Sort, Storage, UnaryOp, ValueId};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) fn check_dim_or_len(
    nodes: &Vec<Expr>,
    id: ValueId,
    d: DimSource,
    buf: u32,
    axis: u32,
) -> (ok: bool)
    requires
        graph_ordered(nodes@),
    ensures
        ok ==> dim_or_len_matches(nodes@, id, d, buf, axis),
{
    let Some(e) = expr_get(nodes, id) else {
        return false;
    };
    match (*e, d) {
        (Expr::Dim { id: did }, DimSource::Sym { dim_id, .. }) => did == dim_id,
        (Expr::IntLit { int_val }, DimSource::Const(v)) => { int_val > 0 && (int_val as u64) == v },
        (Expr::Length { buf: lb, axis: la }, _) => lb == buf && la == axis,
        _ => false,
    }
}

fn check_batch_horner(nodes: &Vec<Expr>, id: ValueId, dims: &Vec<DimSource>, len: usize) -> (ok:
    bool)
    requires
        graph_ordered(nodes@),
        1 <= len <= dims@.len() && dims@.len() < u32::MAX as usize,
    ensures
        ok ==> horner_prefix_matches(
            nodes@,
            id,
            dims@,
            Seq::new(dims@.len(), |ax: int| ax as u32),
            len as nat,
        ),
    decreases len,
{
    if len == 1 {
        let Some(Expr::Coord { axis }) = expr_get(nodes, id) else {
            return false;
        };
        *axis == 0
    } else {
        let Some((lhs, rhs)) = match_bin(nodes, id, BinaryOp::Add) else {
            return false;
        };
        let Some(Expr::Coord { axis }) = expr_get(nodes, rhs) else {
            return false;
        };
        if *axis != (len - 1) as u32 {
            return false;
        }
        let Some((prev, dim_id)) = match_bin(nodes, lhs, BinaryOp::Mul) else {
            return false;
        };
        let dim_ok = match (expr_get(nodes, dim_id), dims[len - 1]) {
            (Some(Expr::Dim { id: did }), DimSource::Sym { dim_id: d2, .. }) => *did == d2,
            (Some(Expr::IntLit { int_val }), DimSource::Const(v)) => {
                *int_val > 0 && (*int_val as u64) == v
            },
            _ => false,
        };
        if !dim_ok {
            return false;
        }
        check_batch_horner(nodes, prev, dims, len - 1)
    }
}

fn check_md_group(nodes: &Vec<Expr>, id: ValueId, head_axis: u32, per_group: u32) -> (ok: bool)
    requires
        graph_ordered(nodes@),
    ensures
        ok ==> md_group_matches(nodes@, id, head_axis, per_group),
{
    if per_group == 1 {
        if let Some(Expr::Coord { axis }) = expr_get(nodes, id) {
            if *axis == head_axis {
                return true;
            }
        }
    }
    let Some((lhs, rhs)) = match_bin(nodes, id, BinaryOp::FloorDiv) else {
        return false;
    };
    let Some(Expr::Coord { axis }) = expr_get(nodes, lhs) else {
        return false;
    };
    let Some(Expr::IntLit { int_val }) = expr_get(nodes, rhs) else {
        return false;
    };
    *axis == head_axis && *int_val == per_group as i64
}

/// Extract `(hg_id, pos_id, comp_id)` from a multi-dim Horner index for buffer `buf`.
fn match_md_index_parts(
    nodes: &Vec<Expr>,
    idx_id: ValueId,
    batch_dims: &Vec<DimSource>,
    h_or_kv: u32,
    seq_dim: DimSource,
    buf: u32,
) -> (out: Option<(ValueId, ValueId, ValueId)>)
    requires
        graph_ordered(nodes@),
        batch_dims@.len() < 60,
    ensures
        out is Some ==> {
            let (hg_id, pos_id, comp_id) = out->Some_0;
            md_index_matches(
                nodes@,
                idx_id,
                batch_dims@,
                h_or_kv,
                seq_dim,
                buf,
                |x: ValueId| x == hg_id,
                |x: ValueId| x == pos_id,
                |x: ValueId| x == comp_id,
            )
        },
{
    let r = batch_dims.len();
    let (mul_d, comp_id) = match_bin(nodes, idx_id, BinaryOp::Add)?;
    let (row_id, d_lit) = match_bin(nodes, mul_d, BinaryOp::Mul)?;
    if !check_dim_or_len(nodes, d_lit, DimSource::Const(128), buf, (r + 2) as u32) {
        return None;
    }
    let (mul_s, pos_id) = match_bin(nodes, row_id, BinaryOp::Add)?;
    let (bh_id, s_id) = match_bin(nodes, mul_s, BinaryOp::Mul)?;
    if !check_dim_or_len(nodes, s_id, seq_dim, buf, (r + 1) as u32) {
        return None;
    }
    let hg_id = if r == 0 {
        bh_id
    } else {
        let (mul_h, hg) = match_bin(nodes, bh_id, BinaryOp::Add)?;
        let (b_pref, h_lit) = match_bin(nodes, mul_h, BinaryOp::Mul)?;
        if !check_dim_or_len(nodes, h_lit, DimSource::Const(h_or_kv as u64), buf, r as u32) {
            return None;
        }
        if !check_batch_horner(nodes, b_pref, batch_dims, r) {
            return None;
        }
        hg
    };
    Some((hg_id, pos_id, comp_id))
}

impl MultiDimAst {
    pub open spec fn shape(self, nodes: Seq<Expr>, spec: &OnlineReduceSpec) -> bool {
        let r = spec.batch_dims@.len() as u32;
        &&& spec.layout is MultiDim
        &&& spec.mask.well_formed()
        &&& node_at(nodes, spec.root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: self.num_fold, rhs: self.mass_fold },
        )
        &&& match node_at(nodes, self.num_fold) {
            Some(Expr::Fold { init, lo, hi, step }) => {
                &&& step == self.num_step && hi == self.s_hi_num
                &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
                &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& dim_or_len_matches(nodes, hi, spec.seq_dim, spec.out_buf, (r + 1) as u32)
            },
            _ => false,
        }
        &&& match node_at(nodes, self.mass_fold) {
            Some(Expr::Fold { init, lo, hi, step }) => {
                &&& step == self.mass_step && hi == self.s_hi_mass
                &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
                &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& dim_or_len_matches(nodes, hi, spec.seq_dim, spec.out_buf, (r + 1) as u32)
            },
            _ => false,
        }
        &&& node_at(nodes, self.num_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.num_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.num_acc, rhs: self.num_term },
        )
        &&& node_at(nodes, self.num_term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.weight_id, rhs: self.v_read },
        )
        &&& node_at(nodes, self.mass_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.mass_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.mass_acc, rhs: self.mass_term },
        )
        &&& self.mass_term == self.weight_id
        // V read: [b..., g, j, c]
        &&& node_at(nodes, self.v_read) == Some(Expr::Read { buf: spec.v_buf, index: self.v_idx })
        &&& md_index_matches(
            nodes,
            self.v_idx,
            spec.batch_dims@,
            spec.kv_heads,
            spec.seq_dim,
            spec.v_buf,
            |x: ValueId| md_group_matches(nodes, x, r, spec.per_group),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 0 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Coord { axis: (r + 2) as u32 }),
        )
        // Weight: masked If or direct Full Exp
        &&& match spec.mask {
            MaskKind::Full => self.weight_id == self.exp_id && self.mask_ast is Full,
            _ => {
                &&& self.zero_w is Some
                &&& node_at(nodes, self.zero_w->Some_0) == Some(
                    Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } },
                )
                &&& node_at(nodes, self.i_coord) == Some(Expr::Coord { axis: (r + 1) as u32 })
                &&& node_at(nodes, self.j_outer) == Some(Expr::Local { depth: 0 })
                &&& self.mask_ast.shape(nodes, spec.mask, self.i_coord, self.j_outer)
                &&& node_at(nodes, self.weight_id) == Some(
                    Expr::If {
                        cond: self.mask_ast.cond_id(),
                        then_expr: self.zero_w->Some_0,
                        else_expr: self.exp_id,
                    },
                )
            },
        }
        &&& node_at(nodes, self.exp_id) == Some(
            Expr::Unary { unary_op: UnaryOp::Exp, arg: self.score_id },
        )
        &&& node_at(nodes, self.score_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: self.dot_id, rhs: self.div_id },
        )
        &&& node_at(nodes, self.div_id) == Some(
            Expr::Unary { unary_op: UnaryOp::Sqrt, arg: self.dim_id },
        )
        &&& node_at(nodes, self.dim_id) == Some(
            Expr::Unary { unary_op: UnaryOp::ToReal, arg: self.feat_w },
        )
        &&& node_at(nodes, self.feat_w) == Some(
            Expr::IntLit { int_val: 128 },
        )
        // Inner 128-element dot product: Q[b..., h, i, d] * K[b..., g, j, d]
        &&& zero_fold_const(nodes, self.dot_id, self.dot_step, 128)
        &&& node_at(nodes, self.dot_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.dot_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.dot_acc, rhs: self.dot_term },
        )
        &&& node_at(nodes, self.dot_term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.q_read, rhs: self.k_read },
        )
        &&& node_at(nodes, self.q_read) == Some(Expr::Read { buf: spec.q_buf, index: self.q_idx })
        &&& md_index_matches(
            nodes,
            self.q_idx,
            spec.batch_dims@,
            spec.heads,
            spec.seq_dim,
            spec.q_buf,
            |x: ValueId| node_at(nodes, x) == Some(Expr::Coord { axis: r }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Coord { axis: (r + 1) as u32 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 0 }),
        )
        &&& node_at(nodes, self.k_read) == Some(Expr::Read { buf: spec.k_buf, index: self.k_idx })
        &&& md_index_matches(
            nodes,
            self.k_idx,
            spec.batch_dims@,
            spec.kv_heads,
            spec.seq_dim,
            spec.k_buf,
            |x: ValueId| md_group_matches(nodes, x, r, spec.per_group),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 2 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 0 }),
        )
    }
}

pub(super) struct MultiDimMatch {
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub kv_heads: u32,
    pub per_group: u32,
    pub mask: MaskKind,
    pub ast: Ghost<MultiDimAst>,
}

fn check_buf_md_shape(
    s: &OpSpec,
    buf: u32,
    batch_dims: &Vec<DimSource>,
    h_or_kv: u32,
    seq_dim: DimSource,
) -> (ok: bool)
    requires
        batch_dims@.len() < 60,
    ensures
        ok ==> {
            let r = batch_dims@.len();
            &&& (buf as int) < s.domain.buffers@.len()
            &&& s.domain.buffers@[buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[buf as int].shape@.len() == r + 3
            &&& (forall|j: int|
                0 <= j < r ==> (#[trigger] batch_dims@[j]).matches_extent(
                    s.domain.buffers@[buf as int].shape@[j],
                ))
            &&& s.domain.buffers@[buf as int].shape@[r as int] == (Extent::Const {
                val: h_or_kv as u64,
            })
            &&& seq_dim.matches_extent(s.domain.buffers@[buf as int].shape@[(r + 1) as int])
            &&& s.domain.buffers@[buf as int].shape@[(r + 2) as int] == (Extent::Const { val: 128 })
        },
{
    let bi = buf as usize;
    let r = batch_dims.len();
    if bi >= s.domain.buffers.len() {
        return false;
    }
    let decl = &s.domain.buffers[bi];
    if !matches!(decl.dtype, Storage::Bf16) || decl.shape.len() != r + 3 {
        return false;
    }
    let mut j: usize = 0;
    while j < r
        invariant
            j <= r,
            r == batch_dims@.len(),
            r < 60,
            bi < s.domain.buffers@.len(),
            decl == &s.domain.buffers@[bi as int],
            decl.dtype == Storage::Bf16,
            decl.shape@.len() == r + 3,
            forall|k: int|
                0 <= k < j ==> (#[trigger] batch_dims@[k]).matches_extent(decl.shape@[k]),
        decreases r - j,
    {
        let ok_ext = match (batch_dims[j], &decl.shape[j]) {
            (DimSource::Const(v1), Extent::Const { val: v2 }) => v1 == *v2,
            (DimSource::Sym { dim_id: d1, .. }, Extent::Dim { dim_id: d2 }) => d1 == *d2,
            _ => false,
        };
        if !ok_ext {
            return false;
        }
        j += 1;
    }
    let ok_h = match &decl.shape[r] {
        Extent::Const { val } => *val == h_or_kv as u64,
        _ => false,
    };
    let ok_s = match (seq_dim, &decl.shape[r + 1]) {
        (DimSource::Const(v1), Extent::Const { val: v2 }) => v1 == *v2,
        (DimSource::Sym { dim_id: d1, .. }, Extent::Dim { dim_id: d2 }) => d1 == *d2,
        _ => false,
    };
    let ok_d = match &decl.shape[r + 2] {
        Extent::Const { val } => *val == 128,
        _ => false,
    };
    ok_h && ok_s && ok_d
}

/// Match a multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]` expression graph.
pub(super) fn match_multidim_ast(
    s: &OpSpec,
    out_buf: u32,
    root: ValueId,
    batch_dims: &Vec<DimSource>,
    heads: u32,
    seq_dim: DimSource,
) -> (out: Option<MultiDimMatch>)
    requires
        graph_ordered(s.math.nodes@),
        batch_dims@.len() < 60,
        heads > 0,
    ensures
        out is Some ==> {
            let m = out->Some_0;
            let r = batch_dims@.len();
            &&& m.kv_heads > 0 && m.per_group > 0
            &&& (heads as u64) == (m.kv_heads as u64) * (m.per_group as u64)
            &&& m.mask.well_formed()
            &&& (m.q_buf as int) < s.domain.buffers@.len()
            &&& (m.k_buf as int) < s.domain.buffers@.len()
            &&& (m.v_buf as int) < s.domain.buffers@.len()
            &&& s.domain.buffers@[m.q_buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[m.k_buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[m.v_buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[m.q_buf as int].shape@.len() == r + 3
            &&& s.domain.buffers@[m.k_buf as int].shape@.len() == r + 3
            &&& s.domain.buffers@[m.v_buf as int].shape@.len() == r + 3
            &&& (forall|j: int|
                0 <= j < r ==> (#[trigger] batch_dims@[j]).matches_extent(
                    s.domain.buffers@[m.q_buf as int].shape@[j],
                ) && batch_dims@[j].matches_extent(s.domain.buffers@[m.k_buf as int].shape@[j])
                    && batch_dims@[j].matches_extent(s.domain.buffers@[m.v_buf as int].shape@[j]))
            &&& s.domain.buffers@[m.q_buf as int].shape@[r as int] == (Extent::Const {
                val: heads as u64,
            })
            &&& s.domain.buffers@[m.k_buf as int].shape@[r as int] == (Extent::Const {
                val: m.kv_heads as u64,
            })
            &&& s.domain.buffers@[m.v_buf as int].shape@[r as int] == (Extent::Const {
                val: m.kv_heads as u64,
            })
            &&& seq_dim.matches_extent(s.domain.buffers@[m.q_buf as int].shape@[(r + 1) as int])
            &&& seq_dim.matches_extent(s.domain.buffers@[m.k_buf as int].shape@[(r + 1) as int])
            &&& seq_dim.matches_extent(s.domain.buffers@[m.v_buf as int].shape@[(r + 1) as int])
            &&& s.domain.buffers@[m.q_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
            &&& s.domain.buffers@[m.k_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
            &&& s.domain.buffers@[m.v_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
            &&& forall|spec: OnlineReduceSpec|
                spec.layout is MultiDim && spec.mask == m.mask && spec.q_buf == m.q_buf
                    && spec.k_buf == m.k_buf && spec.v_buf == m.v_buf && spec.out_buf == out_buf
                    && spec.batch_dims@ == batch_dims@ && spec.heads == heads && spec.kv_heads
                    == m.kv_heads && spec.per_group == m.per_group && spec.seq_dim == seq_dim
                    && spec.root == root ==> #[trigger] m.ast@.shape(s.math.nodes@, &spec)
        },
{
    let nodes = &s.math.nodes;
    let r = batch_dims.len();
    let r_u32 = r as u32;
    let (num_fold, mass_fold) = match_bin(nodes, root, BinaryOp::Div)?;

    let Expr::Fold { init: ni, lo: nl, hi: s_hi_num, step: num_step } = *expr_get(
        nodes,
        num_fold,
    )? else {
        return None;
    };
    let Expr::RealLit { real_val: nzv } = *expr_get(nodes, ni)? else { return None };
    let Expr::IntLit { int_val: nlv } = *expr_get(nodes, nl)? else { return None };
    if nzv.m != 0 || nzv.e != 0 || nlv != 0 || !check_dim_or_len(
        nodes,
        s_hi_num,
        seq_dim,
        out_buf,
        r_u32 + 1,
    ) {
        return None;
    }
    let Expr::Fold { init: mi, lo: ml, hi: s_hi_mass, step: mass_step } = *expr_get(
        nodes,
        mass_fold,
    )? else {
        return None;
    };
    let Expr::RealLit { real_val: mzv } = *expr_get(nodes, mi)? else { return None };
    let Expr::IntLit { int_val: mlv } = *expr_get(nodes, ml)? else { return None };
    if mzv.m != 0 || mzv.e != 0 || mlv != 0 || !check_dim_or_len(
        nodes,
        s_hi_mass,
        seq_dim,
        out_buf,
        r_u32 + 1,
    ) {
        return None;
    }
    let (num_acc, num_term) = match_bin(nodes, num_step, BinaryOp::Add)?;
    let (mass_acc, mass_term) = match_bin(nodes, mass_step, BinaryOp::Add)?;
    let Expr::Local { depth: nad } = *expr_get(nodes, num_acc)? else { return None };
    let Expr::Local { depth: mad } = *expr_get(nodes, mass_acc)? else { return None };
    if nad != 1 || mad != 1 {
        return None;
    }
    let (weight_id, v_read) = match_bin(nodes, num_term, BinaryOp::Mul)?;
    if !vid_eq(weight_id, mass_term) {
        return None;
    }
    // Read V buffer and infer kv_heads and per_group from V's shape

    let Expr::Read { buf: v_buf, index: v_idx } = *expr_get(nodes, v_read)? else { return None };
    if (v_buf as usize) >= s.domain.buffers.len() || s.domain.buffers[v_buf as usize].shape.len()
        != r + 3 {
        return None;
    }
    let Extent::Const { val: kv_u64 } = s.domain.buffers[v_buf as usize].shape[r] else {
        return None;
    };
    if kv_u64 == 0 || kv_u64 > u32::MAX as u64 || (heads as u64) % kv_u64 != 0 {
        return None;
    }
    let kv_heads = kv_u64 as u32;
    let per_group = ((heads as u64) / kv_u64) as u32;
    if per_group == 0 || !check_buf_md_shape(s, v_buf, batch_dims, kv_heads, seq_dim) {
        return None;
    }
    let (vg_id, vj_id, vc_id) = match_md_index_parts(
        nodes,
        v_idx,
        batch_dims,
        kv_heads,
        seq_dim,
        v_buf,
    )?;
    if !check_md_group(nodes, vg_id, r_u32, per_group) {
        return None;
    }
    let Expr::Local { depth: vjd } = *expr_get(nodes, vj_id)? else { return None };
    let Expr::Coord { axis: vca } = *expr_get(nodes, vc_id)? else { return None };
    if vjd != 0 || vca != r_u32 + 2 {
        return None;
    }
    // Match weight: If(mask, 0.0, Exp(score)) or direct Exp(score) for Full

    let (mask, mask_ast, zero_w, exp_id, i_coord, j_outer) = match *expr_get(nodes, weight_id)? {
        Expr::Unary { unary_op: UnaryOp::Exp, .. } => (
            MaskKind::Full,
            Ghost(MaskAst::Full),
            None,
            weight_id,
            weight_id,
            weight_id,
        ),
        Expr::If { cond, then_expr, else_expr } => {
            let Expr::RealLit { real_val: zw } = *expr_get(nodes, then_expr)? else {
                return None;
            };
            if zw.m != 0 || zw.e != 0 {
                return None;
            }
            let (cand_i, cand_j) = match *expr_get(nodes, cond)? {
                Expr::Binary { binary_op: BinaryOp::Lt, lhs, rhs } => (lhs, rhs),
                Expr::Binary { binary_op: BinaryOp::Gt, lhs, rhs } => (rhs, lhs),
                Expr::Binary { binary_op: BinaryOp::Or, lhs, .. } => match *expr_get(nodes, lhs)? {
                    Expr::Binary { binary_op: BinaryOp::Lt, lhs: li, rhs: lj } => (li, lj),
                    Expr::Binary { binary_op: BinaryOp::Gt, lhs: lj, rhs: li } => (li, lj),
                    _ => return None,
                },
                _ => return None,
            };
            let Expr::Coord { axis: ia } = *expr_get(nodes, cand_i)? else { return None };
            let Expr::Local { depth: jd } = *expr_get(nodes, cand_j)? else { return None };
            if ia != r_u32 + 1 || jd != 0 {
                return None;
            }
            let (mk, ma) = match_mask_expr(nodes, cond, cand_i, cand_j)?;
            (mk, ma, Some(then_expr), else_expr, cand_i, cand_j)
        },
        _ => return None,
    };

    let Expr::Unary { unary_op: UnaryOp::Exp, arg: score_id } = *expr_get(nodes, exp_id)? else {
        return None;
    };
    let (dot_id, div_id) = match_bin(nodes, score_id, BinaryOp::Div)?;
    let Expr::Unary { unary_op: UnaryOp::Sqrt, arg: dim_id } = *expr_get(nodes, div_id)? else {
        return None;
    };
    let Expr::Unary { unary_op: UnaryOp::ToReal, arg: feat_w } = *expr_get(nodes, dim_id)? else {
        return None;
    };
    let Expr::IntLit { int_val: fw_v } = *expr_get(nodes, feat_w)? else { return None };
    if fw_v != 128 {
        return None;
    }
    let (dot_step, dot_hi) = match_zero_fold_c(nodes, dot_id)?;
    if dot_hi != 128 {
        return None;
    }
    let (dot_acc, dot_term) = match_bin(nodes, dot_step, BinaryOp::Add)?;
    let Expr::Local { depth: dad } = *expr_get(nodes, dot_acc)? else { return None };
    if dad != 1 {
        return None;
    }
    let (q_read, k_read) = match_bin(nodes, dot_term, BinaryOp::Mul)?;
    let Expr::Read { buf: q_buf, index: q_idx } = *expr_get(nodes, q_read)? else { return None };
    let Expr::Read { buf: k_buf, index: k_idx } = *expr_get(nodes, k_read)? else { return None };
    if !check_buf_md_shape(s, q_buf, batch_dims, heads, seq_dim) || !check_buf_md_shape(
        s,
        k_buf,
        batch_dims,
        kv_heads,
        seq_dim,
    ) {
        return None;
    }
    let (qh_id, qi_id, qd_id) = match_md_index_parts(
        nodes,
        q_idx,
        batch_dims,
        heads,
        seq_dim,
        q_buf,
    )?;
    let Expr::Coord { axis: qha } = *expr_get(nodes, qh_id)? else { return None };
    let Expr::Coord { axis: qia } = *expr_get(nodes, qi_id)? else { return None };
    let Expr::Local { depth: qdd } = *expr_get(nodes, qd_id)? else { return None };
    if qha != r_u32 || qia != r_u32 + 1 || qdd != 0 {
        return None;
    }
    let (kg_id, kj_id, kd_id) = match_md_index_parts(
        nodes,
        k_idx,
        batch_dims,
        kv_heads,
        seq_dim,
        k_buf,
    )?;
    if !check_md_group(nodes, kg_id, r_u32, per_group) {
        return None;
    }
    let Expr::Local { depth: kjd } = *expr_get(nodes, kj_id)? else { return None };
    let Expr::Local { depth: kdd } = *expr_get(nodes, kd_id)? else { return None };
    if kjd != 2 || kdd != 0 {
        return None;
    }
    let ghost ast = MultiDimAst {
        num_fold,
        mass_fold,
        num_step,
        num_acc,
        num_term,
        mass_step,
        mass_acc,
        mass_term,
        weight_id,
        v_read,
        v_idx,
        mask_ast: mask_ast@,
        i_coord,
        j_outer,
        zero_w,
        exp_id,
        score_id,
        dot_id,
        dot_step,
        dot_acc,
        dot_term,
        q_read,
        q_idx,
        k_read,
        k_idx,
        feat_w,
        dim_id,
        div_id,
        s_hi_num,
        s_hi_mass,
    };
    proof {
        lemma_fundamental_div_mod(heads as int, kv_heads as int);
        assert((heads as u64) == (kv_heads as u64) * (per_group as u64));
    }
    Some(MultiDimMatch { q_buf, k_buf, v_buf, kv_heads, per_group, mask, ast: Ghost(ast) })
}

} // verus!
