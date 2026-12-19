//! Pure types and AST predicates for operator-agnostic online rescaled-monoid
//! reductions over 1D flattened and multi-dimensional `[B..., H, S, 128]` /
//! `[B..., KV, S, 128]` specifications.
use crate::tiled::contraction_eval::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{BinaryOp, Expr, OpSpec, Storage, ToleranceScale, ValueId};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Mask predicate over `(query_pos, key_pos)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaskKind {
    Causal,
    Full,
    SlidingWindow { window: u32 },
}

impl MaskKind {
    /// True when key position `j` is active (unmasked) for query position `i`.
    pub open spec fn active(self, i: int, j: int) -> bool {
        match self {
            MaskKind::Causal => j <= i,
            MaskKind::Full => true,
            MaskKind::SlidingWindow { window } => j <= i && i - j < window as int,
        }
    }

    pub open spec fn well_formed(self) -> bool {
        match self {
            MaskKind::SlidingWindow { window } => 1 <= window && window <= 65536,
            _ => true,
        }
    }
}

/// Physical tensor layout of an online rescaled-monoid specification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpecLayout {
    /// 1D flattened `[H*S*128]` / `[KV*S*128]` buffers with `Expr::At` gathers.
    Flat1D,
    /// Multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]` buffers.
    MultiDim,
}

/// Matched AST nodes for a boolean mask predicate (`true` iff key `j` is masked out).
pub ghost enum MaskAst {
    Full,
    CausalLt { cond: ValueId, i_id: ValueId, j_id: ValueId },
    CausalGt { cond: ValueId, j_id: ValueId, i_id: ValueId },
    Window {
        cond: ValueId,
        causal_id: ValueId,
        causal_gt: bool,
        win_id: ValueId,
        win_gt: bool,
        sub_id: ValueId,
        i_id: ValueId,
        j_id: ValueId,
        w_lit: ValueId,
    },
}

/// Matched AST nodes for a 1D flattened `[H*S*128]` / `[KV*S*128]` `Expr::At` spec.
pub ghost struct Flat1DAst {
    pub num_fold: ValueId,
    pub mass_fold: ValueId,
    pub num_step: ValueId,
    pub num_acc: ValueId,
    pub num_term: ValueId,
    pub mass_step: ValueId,
    pub mass_acc: ValueId,
    pub mass_term: ValueId,
    pub weight_at: ValueId,
    pub v_at: ValueId,
    pub choice: ValueId,
    pub mask_ast: MaskAst,
    pub zero_w: Option<ValueId>,
    pub exp_id: ValueId,
    pub score_id: ValueId,
    pub dot_id: ValueId,
    pub dot_step: ValueId,
    pub dot_acc: ValueId,
    pub dot_term: ValueId,
    pub q_at: ValueId,
    pub k_at: ValueId,
    pub q_read: ValueId,
    pub k_read: ValueId,
    pub v_read: ValueId,
    pub q_idx: ValueId,
    pub k_idx: ValueId,
    pub v_idx: ValueId,
    pub q_base: ValueId,
    pub k_base: ValueId,
    pub v_base: ValueId,
    pub q_d: ValueId,
    pub k_d: ValueId,
    pub q_coord: ValueId,
    pub k_coord: ValueId,
    pub v_coord: ValueId,
    pub pair_id: ValueId,
    pub time_id: ValueId,
    pub query_id: ValueId,
    pub i_id: ValueId,
    pub j_id: ValueId,
    pub head_id: ValueId,
    pub group_id: ValueId,
    pub pg_id: Option<ValueId>,
    pub group_base: ValueId,
    pub key_id: ValueId,
    pub feat_w: ValueId,
    pub dim_id: ValueId,
    pub div_id: ValueId,
    pub out_coord: ValueId,
    pub out_w: ValueId,
    pub out_stride: ValueId,
    pub out_row: ValueId,
    pub first_id: ValueId,
    pub mass_idx: ValueId,
    pub weight_idx: ValueId,
    pub mass_j: ValueId,
    pub weight_j: ValueId,
    pub comp_id: ValueId,
    pub key_at: ValueId,
}

/// Matched AST nodes for a multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]` spec.
pub ghost struct MultiDimAst {
    pub num_fold: ValueId,
    pub mass_fold: ValueId,
    pub num_step: ValueId,
    pub num_acc: ValueId,
    pub num_term: ValueId,
    pub mass_step: ValueId,
    pub mass_acc: ValueId,
    pub mass_term: ValueId,
    pub weight_id: ValueId,
    pub v_read: ValueId,
    pub v_idx: ValueId,
    pub mask_ast: MaskAst,
    pub i_coord: ValueId,
    pub j_outer: ValueId,
    pub zero_w: Option<ValueId>,
    pub exp_id: ValueId,
    pub score_id: ValueId,
    pub dot_id: ValueId,
    pub dot_step: ValueId,
    pub dot_acc: ValueId,
    pub dot_term: ValueId,
    pub q_read: ValueId,
    pub q_idx: ValueId,
    pub k_read: ValueId,
    pub k_idx: ValueId,
    pub feat_w: ValueId,
    pub dim_id: ValueId,
    pub div_id: ValueId,
    pub s_hi_num: ValueId,
    pub s_hi_mass: ValueId,
}

/// Verified contract projection for an online rescaled-monoid reduction.
#[derive(Debug, PartialEq, Eq)]
pub struct OnlineReduceSpec {
    pub layout: SpecLayout,
    pub mask: MaskKind,
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub out_buf: u32,
    pub batch_dims: Vec<DimSource>,
    pub heads: u32,
    pub kv_heads: u32,
    pub per_group: u32,
    pub seq_dim: DimSource,
    pub out_dtype: Storage,
    pub abs_tol: CoreDy,
    pub rel_tol: CoreDy,
    pub scale: ToleranceScale,
    pub root: ValueId,
}

/// Exact BF16 inner product over `0..d_end` at flat row indices `(q_row, k_row)`.
pub open spec fn flat_dot_real(
    inp: &InputState,
    q_buf: int,
    k_buf: int,
    q_sh: Shape,
    k_sh: Shape,
    q_row: int,
    k_row: int,
    d_end: nat,
) -> real
    decreases d_end,
{
    if d_end == 0 {
        0real
    } else {
        let d = (d_end - 1) as int;
        let qv = Storage::Bf16.decode(old_bits(inp, q_buf, coord(q_sh, q_row * 128 + d)));
        let kv = Storage::Bf16.decode(old_bits(inp, k_buf, coord(k_sh, k_row * 128 + d)));
        flat_dot_real(inp, q_buf, k_buf, q_sh, k_sh, q_row, k_row, (d_end - 1) as nat) + qv * kv
    }
}

/// Triggerable wrapper for a single V-tensor entry along key axis `j`.
pub open spec fn v_entry_bits(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    b_flat: int,
    group: int,
    comp: int,
    j: int,
) -> int {
    let seq_len = spec.seq_dim.eval(inp);
    let v_sh = buffer_shape(s, inp, spec.v_buf as int);
    let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
    old_bits(inp, spec.v_buf as int, coord(v_sh, k_row * 128 + comp))
}

/// Exact `weighted::Samples` for one logical output coordinate `(b_flat, head, i, comp)`.
pub open spec fn row_samples(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    b_flat: int,
    head: int,
    i: int,
    comp: int,
) -> Samples {
    let seq_len = spec.seq_dim.eval(inp);
    let q_sh = buffer_shape(s, inp, spec.q_buf as int);
    let k_sh = buffer_shape(s, inp, spec.k_buf as int);
    let v_sh = buffer_shape(s, inp, spec.v_buf as int);
    let q_row = (b_flat * (spec.heads as int) + head) * seq_len + i;
    let group = head / (spec.per_group as int);
    Samples {
        scores: Seq::new(
            seq_len as nat,
            |j: int|
                {
                    let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
                    scale::ideal(
                        flat_dot_real(
                            inp,
                            spec.q_buf as int,
                            spec.k_buf as int,
                            q_sh,
                            k_sh,
                            q_row,
                            k_row,
                            128,
                        ),
                    )
                },
        ),
        active: Seq::new(seq_len as nat, |j: int| spec.mask.active(i, j)),
        values: Seq::new(
            seq_len as nat,
            |j: int|
                {
                    let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
                    let bits = old_bits(inp, spec.v_buf as int, coord(v_sh, k_row * 128 + comp));
                    Cut::point(Storage::Bf16.decode(bits))
                },
        ),
    }
}

/// Extract `(b_flat, head, i, comp)` from a legal output coordinate `p`.
pub open spec fn split_out_coord(spec: &OnlineReduceSpec, inp: &InputState, p: Shape) -> (
    int,
    int,
    int,
    int,
) {
    let seq_len = spec.seq_dim.eval(inp);
    match spec.layout {
        SpecLayout::Flat1D => {
            let idx = p[0];
            let q_row = idx / 128;
            let comp = idx % 128;
            let head = q_row / seq_len;
            let i = q_row % seq_len;
            (0, head, i, comp)
        },
        SpecLayout::MultiDim => {
            let r = spec.batch_dims@.len() as int;
            let bsh = eval_dims(spec.batch_dims@, inp);
            let b_flat = if r == 0 {
                0
            } else {
                horner_flat(bsh, p.subrange(0, r))
            };
            (b_flat, p[r], p[r + 1], p[r + 2])
        },
    }
}

/// Dimension expression matching `d` or `Expr::Length { buf, axis }`.
pub open spec fn dim_or_len_matches(
    nodes: Seq<Expr>,
    id: ValueId,
    d: DimSource,
    buf: u32,
    axis: u32,
) -> bool {
    dim_expr_matches(nodes, id, d) || node_at(nodes, id) == Some(Expr::Length { buf, axis })
}

/// Inner dot-product local frame prepending `(d, acc)` onto an outer frame.
pub open spec fn dot_frame(d: int, a: Value, outer: Seq<Value>) -> Seq<Value> {
    seq![Value::Int(d), a] + outer
}

/// Pure AST predicate for `group = head / per_group` (allowing bare `head` when `per_group == 1`).
pub open spec fn group_expr_matches(
    nodes: Seq<Expr>,
    id: ValueId,
    head_id: ValueId,
    per_group: u32,
) -> bool {
    if per_group == 1 && id == head_id {
        true
    } else {
        match node_at(nodes, id) {
            Some(Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs, rhs }) => {
                &&& lhs == head_id
                &&& node_at(nodes, rhs) == Some(Expr::IntLit { int_val: per_group as i64 })
            },
            _ => false,
        }
    }
}

/// Pure AST predicate for `group = Coord(r) / per_group` (or bare `Coord(r)` when `per_group == 1`).
pub open spec fn md_group_matches(
    nodes: Seq<Expr>,
    id: ValueId,
    head_axis: u32,
    per_group: u32,
) -> bool {
    if per_group == 1 && node_at(nodes, id) == Some(Expr::Coord { axis: head_axis }) {
        true
    } else {
        match node_at(nodes, id) {
            Some(Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs, rhs }) => {
                &&& node_at(nodes, lhs) == Some(Expr::Coord { axis: head_axis })
                &&& node_at(nodes, rhs) == Some(Expr::IntLit { int_val: per_group as i64 })
            },
            _ => false,
        }
    }
}

/// Pure AST predicate for a multi-dim Horner index of `[b..., head_or_group, pos, comp]`.
pub open spec fn md_index_matches(
    nodes: Seq<Expr>,
    idx_id: ValueId,
    batch_dims: Seq<DimSource>,
    h_or_kv: u32,
    seq_dim: DimSource,
    buf: u32,
    hg_check: spec_fn(ValueId) -> bool,
    pos_check: spec_fn(ValueId) -> bool,
    comp_check: spec_fn(ValueId) -> bool,
) -> bool {
    let r = batch_dims.len();
    match node_at(nodes, idx_id) {
        Some(Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_d, rhs: comp_id }) => {
            &&& comp_check(comp_id)
            &&& match node_at(nodes, mul_d) {
                Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: row_id, rhs: d_lit }) => {
                    &&& dim_or_len_matches(nodes, d_lit, DimSource::Const(128), buf, (r + 2) as u32)
                    &&& match node_at(nodes, row_id) {
                        Some(
                            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_s, rhs: pos_id },
                        ) => {
                            &&& pos_check(pos_id)
                            &&& match node_at(nodes, mul_s) {
                                Some(
                                    Expr::Binary {
                                        binary_op: BinaryOp::Mul,
                                        lhs: bh_id,
                                        rhs: s_id,
                                    },
                                ) => {
                                    &&& dim_or_len_matches(
                                        nodes,
                                        s_id,
                                        seq_dim,
                                        buf,
                                        (r + 1) as u32,
                                    )
                                    &&& if r == 0 {
                                        hg_check(bh_id)
                                    } else {
                                        match node_at(nodes, bh_id) {
                                            Some(
                                                Expr::Binary {
                                                    binary_op: BinaryOp::Add,
                                                    lhs: mul_h,
                                                    rhs: hg_id,
                                                },
                                            ) => {
                                                &&& hg_check(hg_id)
                                                &&& match node_at(nodes, mul_h) {
                                                    Some(
                                                        Expr::Binary {
                                                            binary_op: BinaryOp::Mul,
                                                            lhs: b_pref,
                                                            rhs: h_lit,
                                                        },
                                                    ) => {
                                                        &&& dim_or_len_matches(
                                                            nodes,
                                                            h_lit,
                                                            DimSource::Const(h_or_kv as u64),
                                                            buf,
                                                            r as u32,
                                                        )
                                                        &&& horner_prefix_matches(
                                                            nodes,
                                                            b_pref,
                                                            batch_dims,
                                                            Seq::new(r, |ax: int| ax as u32),
                                                            r,
                                                        )
                                                    },
                                                    _ => false,
                                                }
                                            },
                                            _ => false,
                                        }
                                    }
                                },
                                _ => false,
                            }
                        },
                        _ => false,
                    }
                },
                _ => false,
            }
        },
        _ => false,
    }
}

impl MaskAst {
    pub open spec fn shape(
        self,
        nodes: Seq<Expr>,
        mask: MaskKind,
        i_id: ValueId,
        j_id: ValueId,
    ) -> bool {
        match (self, mask) {
            (MaskAst::Full, MaskKind::Full) => true,
            (MaskAst::CausalLt { cond, i_id: ci, j_id: cj }, MaskKind::Causal) => {
                &&& ci == i_id && cj == j_id
                &&& node_at(nodes, cond) == Some(
                    Expr::Binary { binary_op: BinaryOp::Lt, lhs: i_id, rhs: j_id },
                )
            },
            (MaskAst::CausalGt { cond, j_id: cj, i_id: ci }, MaskKind::Causal) => {
                &&& ci == i_id && cj == j_id
                &&& node_at(nodes, cond) == Some(
                    Expr::Binary { binary_op: BinaryOp::Gt, lhs: j_id, rhs: i_id },
                )
            },
            (
                MaskAst::Window {
                    cond,
                    causal_id,
                    causal_gt,
                    win_id,
                    win_gt,
                    sub_id,
                    i_id: wi,
                    j_id: wj,
                    w_lit,
                },
                MaskKind::SlidingWindow { window },
            ) => {
                &&& window >= 1 && wi == i_id && wj == j_id
                &&& node_at(nodes, cond) == Some(
                    Expr::Binary { binary_op: BinaryOp::Or, lhs: causal_id, rhs: win_id },
                )
                &&& if causal_gt {
                    node_at(nodes, causal_id) == Some(
                        Expr::Binary { binary_op: BinaryOp::Gt, lhs: j_id, rhs: i_id },
                    )
                } else {
                    node_at(nodes, causal_id) == Some(
                        Expr::Binary { binary_op: BinaryOp::Lt, lhs: i_id, rhs: j_id },
                    )
                }
                &&& node_at(nodes, sub_id) == Some(
                    Expr::Binary { binary_op: BinaryOp::Sub, lhs: i_id, rhs: j_id },
                )
                &&& if win_gt {
                    &&& node_at(nodes, win_id) == Some(
                        Expr::Binary { binary_op: BinaryOp::Gt, lhs: sub_id, rhs: w_lit },
                    )
                    &&& node_at(nodes, w_lit) == Some(
                        Expr::IntLit { int_val: ((window as i64) - 1) as i64 },
                    )
                } else {
                    &&& node_at(nodes, win_id) == Some(
                        Expr::Binary { binary_op: BinaryOp::Ge, lhs: sub_id, rhs: w_lit },
                    )
                    &&& node_at(nodes, w_lit) == Some(Expr::IntLit { int_val: window as i64 })
                }
            },
            _ => false,
        }
    }

    pub open spec fn cond_id(self) -> ValueId {
        match self {
            MaskAst::Full => ValueId { node: 0, output: 0 },
            MaskAst::CausalLt { cond, .. }
            | MaskAst::CausalGt { cond, .. }
            | MaskAst::Window { cond, .. } => cond,
        }
    }
}

} // verus!
