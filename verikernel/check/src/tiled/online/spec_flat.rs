//! 1D flattened `[H*S*128]` / `[KV*S*128]` `Expr::At` AST matcher
//! (supporting `Causal`, `Full`, and `SlidingWindow`, arbitrary buffer IDs,
//! `G >= 1`, and `Bf16 | F32` output).
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::{BinaryOp, Expr, Extent, OpSpec, Storage, UnaryOp, ValueId};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) fn vid_eq(a: ValueId, b: ValueId) -> (ok: bool)
    ensures
        ok <==> a == b,
{
    a.node == b.node && a.output == b.output
}

pub(super) fn expr_get(nodes: &Vec<Expr>, id: ValueId) -> (out: Option<&Expr>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some <==> before(id, nodes@.len() as int),
        out is Some ==> *out->Some_0 == nodes@[id.node as int],
        out is Some ==> node_at(nodes@, id) == Some(*out->Some_0),
{
    let idx = id.node as usize;
    if id.output == 0 && idx < nodes.len() {
        Some(&nodes[idx])
    } else {
        None
    }
}

pub(super) fn match_bin(nodes: &Vec<Expr>, id: ValueId, op: BinaryOp) -> (out: Option<
    (ValueId, ValueId),
>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> node_at(nodes@, id) == Some(
            Expr::Binary { binary_op: op, lhs: out->Some_0.0, rhs: out->Some_0.1 },
        ),
{
    let Expr::Binary { binary_op, lhs, rhs } = *expr_get(nodes, id)? else {
        return None;
    };
    let eq =
        matches!(
        (binary_op, op),
        (BinaryOp::Add, BinaryOp::Add)
            | (BinaryOp::Sub, BinaryOp::Sub)
            | (BinaryOp::Mul, BinaryOp::Mul)
            | (BinaryOp::Div, BinaryOp::Div)
            | (BinaryOp::FloorDiv, BinaryOp::FloorDiv)
            | (BinaryOp::Mod, BinaryOp::Mod)
            | (BinaryOp::Lt, BinaryOp::Lt)
            | (BinaryOp::Le, BinaryOp::Le)
            | (BinaryOp::Gt, BinaryOp::Gt)
            | (BinaryOp::Ge, BinaryOp::Ge)
            | (BinaryOp::Or, BinaryOp::Or)
    );
    if eq {
        Some((lhs, rhs))
    } else {
        None
    }
}

pub(super) fn match_mask_expr(
    nodes: &Vec<Expr>,
    cond: ValueId,
    expected_i: ValueId,
    expected_j: ValueId,
) -> (out: Option<(MaskKind, Ghost<MaskAst>)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> {
            let (mk, ma) = out->Some_0;
            mk.well_formed() && !(mk is Full) && ma@.shape(nodes@, mk, expected_i, expected_j)
                && ma@.cond_id() == cond
        },
{
    let Expr::Binary { binary_op, lhs, rhs } = *expr_get(nodes, cond)? else {
        return None;
    };
    match binary_op {
        BinaryOp::Lt => {
            if vid_eq(lhs, expected_i) && vid_eq(rhs, expected_j) {
                Some(
                    (
                        MaskKind::Causal,
                        Ghost(MaskAst::CausalLt { cond, i_id: expected_i, j_id: expected_j }),
                    ),
                )
            } else {
                None
            }
        },
        BinaryOp::Gt => {
            if vid_eq(lhs, expected_j) && vid_eq(rhs, expected_i) {
                Some(
                    (
                        MaskKind::Causal,
                        Ghost(MaskAst::CausalGt { cond, j_id: expected_j, i_id: expected_i }),
                    ),
                )
            } else {
                None
            }
        },
        BinaryOp::Or => {
            let (causal_gt, ok_c) = match *expr_get(nodes, lhs)? {
                Expr::Binary { binary_op: BinaryOp::Lt, lhs: cl, rhs: cr } => (
                    false,
                    vid_eq(cl, expected_i) && vid_eq(cr, expected_j),
                ),
                Expr::Binary { binary_op: BinaryOp::Gt, lhs: cl, rhs: cr } => (
                    true,
                    vid_eq(cl, expected_j) && vid_eq(cr, expected_i),
                ),
                _ => (false, false),
            };
            if !ok_c {
                return None;
            }
            let Expr::Binary { binary_op: wop, lhs: sub_id, rhs: w_lit } = *expr_get(
                nodes,
                rhs,
            )? else {
                return None;
            };
            let (sl, sr) = match_bin(nodes, sub_id, BinaryOp::Sub)?;
            if !vid_eq(sl, expected_i) || !vid_eq(sr, expected_j) {
                return None;
            }
            let Expr::IntLit { int_val: wv } = *expr_get(nodes, w_lit)? else {
                return None;
            };
            match wop {
                BinaryOp::Ge => {
                    if wv < 1 {
                        return None;
                    }
                    if wv > 65536 {
                        return None;
                    }
                    let window = wv as u32;
                    Some(
                        (
                            MaskKind::SlidingWindow { window },
                            Ghost(
                                MaskAst::Window {
                                    cond,
                                    causal_id: lhs,
                                    causal_gt,
                                    win_id: rhs,
                                    win_gt: false,
                                    sub_id,
                                    i_id: expected_i,
                                    j_id: expected_j,
                                    w_lit,
                                },
                            ),
                        ),
                    )
                },
                BinaryOp::Gt => {
                    if wv < 0 {
                        return None;
                    }
                    if wv >= 65536 {
                        return None;
                    }
                    let window = (wv + 1) as u32;
                    Some(
                        (
                            MaskKind::SlidingWindow { window },
                            Ghost(
                                MaskAst::Window {
                                    cond,
                                    causal_id: lhs,
                                    causal_gt,
                                    win_id: rhs,
                                    win_gt: true,
                                    sub_id,
                                    i_id: expected_i,
                                    j_id: expected_j,
                                    w_lit,
                                },
                            ),
                        ),
                    )
                },
                _ => None,
            }
        },
        _ => None,
    }
}

pub open spec fn zero_fold_const(
    nodes: Seq<Expr>,
    fold_id: ValueId,
    step_id: ValueId,
    hi_val: i64,
) -> bool {
    match node_at(nodes, fold_id) {
        Some(Expr::Fold { init, lo, hi, step }) => {
            &&& step == step_id
            &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
            &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
            &&& node_at(nodes, hi) == Some(Expr::IntLit { int_val: hi_val })
        },
        _ => false,
    }
}

impl Flat1DAst {
    pub open spec fn shape(self, nodes: Seq<Expr>, spec: &OnlineReduceSpec) -> bool {
        let time = spec.seq_dim.min_val() as i64;
        let q_len = ((spec.heads as int) * (time as int) * 128) as u64;
        let kv_len = ((spec.kv_heads as int) * (time as int) * 128) as u64;
        let pairs = ((spec.heads as int) * (time as int) * (time as int)) as u64;
        &&& spec.layout is Flat1D
        &&& spec.seq_dim == DimSource::Const(time as u64)
        &&& spec.mask.well_formed()
        &&& node_at(nodes, spec.root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: self.num_fold, rhs: self.mass_fold },
        )
        &&& zero_fold_const(nodes, self.num_fold, self.num_step, time)
        &&& zero_fold_const(nodes, self.mass_fold, self.mass_step, time)
        &&& node_at(nodes, self.num_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.num_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.num_acc, rhs: self.num_term },
        )
        &&& node_at(nodes, self.num_term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.weight_at, rhs: self.v_at },
        )
        &&& node_at(nodes, self.mass_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.mass_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.mass_acc, rhs: self.mass_term },
        )
        &&& node_at(nodes, self.mass_term) == Some(
            Expr::At { value: self.choice, extent: pairs, index: self.mass_idx },
        )
        &&& node_at(nodes, self.weight_at) == Some(
            Expr::At { value: self.choice, extent: pairs, index: self.weight_idx },
        )
        &&& match spec.mask {
            MaskKind::Full => self.choice == self.exp_id && self.mask_ast is Full,
            _ => {
                &&& self.zero_w is Some
                &&& node_at(nodes, self.zero_w->Some_0) == Some(
                    Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } },
                )
                &&& self.mask_ast.shape(nodes, spec.mask, self.i_id, self.j_id)
                &&& node_at(nodes, self.choice) == Some(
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
        &&& node_at(nodes, self.feat_w) == Some(Expr::IntLit { int_val: 128 })
        &&& zero_fold_const(nodes, self.dot_id, self.dot_step, 128)
        &&& node_at(nodes, self.dot_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.dot_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.dot_acc, rhs: self.dot_term },
        )
        &&& node_at(nodes, self.dot_term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.q_at, rhs: self.k_at },
        )
        &&& node_at(nodes, self.q_at) == Some(
            Expr::At { value: self.q_read, extent: q_len, index: self.q_idx },
        )
        &&& node_at(nodes, self.k_at) == Some(
            Expr::At { value: self.k_read, extent: kv_len, index: self.k_idx },
        )
        &&& node_at(nodes, self.q_read) == Some(Expr::Read { buf: spec.q_buf, index: self.q_coord })
        &&& node_at(nodes, self.k_read) == Some(Expr::Read { buf: spec.k_buf, index: self.k_coord })
        &&& node_at(nodes, self.q_coord) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.k_coord) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.q_idx) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.q_base, rhs: self.q_d },
        )
        &&& node_at(nodes, self.k_idx) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.k_base, rhs: self.k_d },
        )
        &&& node_at(nodes, self.q_d) == Some(Expr::Local { depth: 0 })
        &&& node_at(nodes, self.k_d) == Some(Expr::Local { depth: 0 })
        &&& node_at(nodes, self.q_base) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.query_id, rhs: self.feat_w },
        )
        &&& node_at(nodes, self.k_base) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.key_id, rhs: self.feat_w },
        )
        &&& node_at(nodes, self.pair_id) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.time_id) == Some(Expr::IntLit { int_val: time })
        &&& node_at(nodes, self.query_id) == Some(
            Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: self.pair_id, rhs: self.time_id },
        )
        &&& node_at(nodes, self.j_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Mod, lhs: self.pair_id, rhs: self.time_id },
        )
        &&& !(spec.mask is Full) ==> node_at(nodes, self.i_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Mod, lhs: self.query_id, rhs: self.time_id },
        )
        &&& node_at(nodes, self.head_id) == Some(
            Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: self.query_id, rhs: self.time_id },
        )
        &&& group_expr_matches(nodes, self.group_id, self.head_id, spec.per_group)
        &&& node_at(nodes, self.group_base) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.group_id, rhs: self.time_id },
        )
        &&& node_at(nodes, self.key_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.group_base, rhs: self.j_id },
        )
        &&& node_at(nodes, self.out_coord) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.out_w) == Some(Expr::IntLit { int_val: 128 })
        &&& node_at(nodes, self.out_stride) == Some(Expr::IntLit { int_val: time })
        &&& node_at(nodes, self.out_row) == Some(
            Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: self.out_coord, rhs: self.out_w },
        )
        &&& node_at(nodes, self.first_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.out_row, rhs: self.out_stride },
        )
        &&& node_at(nodes, self.mass_j) == Some(Expr::Local { depth: 0 })
        &&& node_at(nodes, self.weight_j) == Some(Expr::Local { depth: 0 })
        &&& node_at(nodes, self.mass_idx) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.first_id, rhs: self.mass_j },
        )
        &&& node_at(nodes, self.weight_idx) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.first_id, rhs: self.weight_j },
        )
        &&& node_at(nodes, self.comp_id) == Some(
            Expr::Binary { binary_op: BinaryOp::Mod, lhs: self.out_coord, rhs: self.out_w },
        )
        &&& node_at(nodes, self.v_at) == Some(
            Expr::At { value: self.v_read, extent: kv_len, index: self.v_idx },
        )
        &&& node_at(nodes, self.v_read) == Some(Expr::Read { buf: spec.v_buf, index: self.v_coord })
        &&& node_at(nodes, self.v_coord) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.v_idx) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.v_base, rhs: self.comp_id },
        )
        &&& node_at(nodes, self.v_base) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.key_at, rhs: self.out_w },
        )
        &&& node_at(nodes, self.key_at) == Some(
            Expr::At { value: self.key_id, extent: pairs, index: self.weight_idx },
        )
    }
}

pub(super) struct Flat1DMatch {
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub per_group: u32,
    pub time: u32,
    pub mask: MaskKind,
    pub ast: Ghost<Flat1DAst>,
}

pub(super) fn match_zero_fold_c(nodes: &Vec<Expr>, id: ValueId) -> (out: Option<(ValueId, i64)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> zero_fold_const(nodes@, id, out->Some_0.0, out->Some_0.1),
{
    let Expr::Fold { init, lo, hi, step } = *expr_get(nodes, id)? else {
        return None;
    };
    let Expr::RealLit { real_val } = *expr_get(nodes, init)? else {
        return None;
    };
    if real_val.m != 0 || real_val.e != 0 {
        return None;
    }
    let Expr::IntLit { int_val: lo_v } = *expr_get(nodes, lo)? else {
        return None;
    };
    let Expr::IntLit { int_val: hi_v } = *expr_get(nodes, hi)? else {
        return None;
    };
    if lo_v != 0 {
        return None;
    }
    Some((step, hi_v))
}

fn match_bf16_1d_len(s: &OpSpec, buf: u32) -> (out: Option<u64>)
    ensures
        out is Some ==> {
            &&& (buf as int) < s.domain.buffers@.len()
            &&& s.domain.buffers@[buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[buf as int].shape@.len() == 1
            &&& s.domain.buffers@[buf as int].shape@[0] == (Extent::Const { val: out->Some_0 })
        },
{
    let bi = buf as usize;
    if bi >= s.domain.buffers.len() {
        return None;
    }
    let decl = &s.domain.buffers[bi];
    if !matches!(decl.dtype, Storage::Bf16) || decl.shape.len() != 1 {
        return None;
    }
    let Extent::Const { val } = decl.shape[0] else {
        return None;
    };
    Some(val)
}

/// Match a 1D flattened `[H*S*128]` / `[KV*S*128]` `Expr::At` expression graph.
pub(super) fn match_flat1d_ast(s: &OpSpec, out_buf: u32, root: ValueId, o_len: u64) -> (out: Option<
    Flat1DMatch,
>)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        out is Some ==> {
            let m = out->Some_0;
            &&& m.heads > 0 && m.kv_heads > 0 && m.per_group > 0 && m.time > 0
            &&& (m.heads as u64) == (m.kv_heads as u64) * (m.per_group as u64)
            &&& o_len == (m.heads as u64) * (m.time as u64) * 128u64
            &&& (m.q_buf as int) < s.domain.buffers@.len()
            &&& (m.k_buf as int) < s.domain.buffers@.len()
            &&& (m.v_buf as int) < s.domain.buffers@.len()
            &&& s.domain.buffers@[m.q_buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[m.k_buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[m.v_buf as int].dtype == Storage::Bf16
            &&& s.domain.buffers@[m.q_buf as int].shape@ == seq![Extent::Const { val: o_len }]
            &&& s.domain.buffers@[m.k_buf as int].shape@ == seq![
                Extent::Const { val: ((m.kv_heads as int) * (m.time as int) * 128) as u64 },
            ]
            &&& s.domain.buffers@[m.v_buf as int].shape@ == seq![
                Extent::Const { val: ((m.kv_heads as int) * (m.time as int) * 128) as u64 },
            ]
            &&& m.mask.well_formed()
            &&& forall|spec: OnlineReduceSpec|
                spec.layout is Flat1D && spec.mask == m.mask && spec.q_buf == m.q_buf && spec.k_buf
                    == m.k_buf && spec.v_buf == m.v_buf && spec.out_buf == out_buf && spec.heads
                    == m.heads && spec.kv_heads == m.kv_heads && spec.per_group == m.per_group
                    && spec.seq_dim == DimSource::Const(m.time as u64) && spec.root == root
                    ==> #[trigger] m.ast@.shape(s.math.nodes@, &spec)
        },
{
    let nodes = &s.math.nodes;
    let (num_fold, mass_fold) = match_bin(nodes, root, BinaryOp::Div)?;
    let (num_step, time_n) = match_zero_fold_c(nodes, num_fold)?;
    let (mass_step, time_m) = match_zero_fold_c(nodes, mass_fold)?;
    if time_n != time_m || time_n <= 0 || time_n > u32::MAX as i64 {
        return None;
    }
    let time = time_n as u32;
    let (num_acc, num_term) = match_bin(nodes, num_step, BinaryOp::Add)?;
    let (mass_acc, mass_term) = match_bin(nodes, mass_step, BinaryOp::Add)?;
    let Expr::Local { depth: nd } = *expr_get(nodes, num_acc)? else { return None };
    let Expr::Local { depth: md } = *expr_get(nodes, mass_acc)? else { return None };
    if nd != 1 || md != 1 {
        return None;
    }
    let (weight_at, v_at) = match_bin(nodes, num_term, BinaryOp::Mul)?;
    let Expr::At { value: choice, extent: pairs, index: mass_idx } = *expr_get(
        nodes,
        mass_term,
    )? else {
        return None;
    };
    let Expr::At { value: choice2, extent: pairs2, index: weight_idx } = *expr_get(
        nodes,
        weight_at,
    )? else {
        return None;
    };
    if !vid_eq(choice, choice2) || pairs != pairs2 {
        return None;
    }
    let Expr::At { value: v_read, extent: kv_len, index: v_idx } = *expr_get(nodes, v_at)? else {
        return None;
    };
    let Expr::Read { buf: v_buf, index: v_coord } = *expr_get(nodes, v_read)? else {
        return None;
    };
    let Expr::Coord { axis: v_ax } = *expr_get(nodes, v_coord)? else { return None };
    if v_ax != 0 || match_bf16_1d_len(s, v_buf)? != kv_len {
        return None;
    }
    let (v_base, comp_id) = match_bin(nodes, v_idx, BinaryOp::Add)?;
    let (key_at, out_w) = match_bin(nodes, v_base, BinaryOp::Mul)?;
    let Expr::At { value: key_id, extent: key_ext, index: key_at_idx } = *expr_get(
        nodes,
        key_at,
    )? else {
        return None;
    };
    if key_ext != pairs || !vid_eq(key_at_idx, weight_idx) {
        return None;
    }
    let (out_coord, out_w2) = match_bin(nodes, comp_id, BinaryOp::Mod)?;
    if !vid_eq(out_w, out_w2) {
        return None;
    }
    let Expr::Coord { axis: oa } = *expr_get(nodes, out_coord)? else { return None };
    let Expr::IntLit { int_val: ow_v } = *expr_get(nodes, out_w)? else { return None };
    if oa != 0 || ow_v != 128 {
        return None;
    }
    let (first_id, mass_j) = match_bin(nodes, mass_idx, BinaryOp::Add)?;
    let (first_id2, weight_j) = match_bin(nodes, weight_idx, BinaryOp::Add)?;
    if !vid_eq(first_id, first_id2) {
        return None;
    }
    let Expr::Local { depth: mj_d } = *expr_get(nodes, mass_j)? else { return None };
    let Expr::Local { depth: wj_d } = *expr_get(nodes, weight_j)? else { return None };
    if mj_d != 0 || wj_d != 0 {
        return None;
    }
    let (out_row, out_stride) = match_bin(nodes, first_id, BinaryOp::Mul)?;
    let (out_coord2, out_w3) = match_bin(nodes, out_row, BinaryOp::FloorDiv)?;
    let Expr::IntLit { int_val: os_v } = *expr_get(nodes, out_stride)? else { return None };
    if !vid_eq(out_coord2, out_coord) || !vid_eq(out_w3, out_w) || os_v != time_n {
        return None;
    }
    let (group_base, j_id) = match_bin(nodes, key_id, BinaryOp::Add)?;
    let (group_id, time_id) = match_bin(nodes, group_base, BinaryOp::Mul)?;
    let (pair_id, time_id_j) = match_bin(nodes, j_id, BinaryOp::Mod)?;
    if !vid_eq(time_id, time_id_j) {
        return None;
    }
    let Expr::Coord { axis: pa } = *expr_get(nodes, pair_id)? else { return None };
    let Expr::IntLit { int_val: tv } = *expr_get(nodes, time_id)? else { return None };
    if pa != 0 || tv != time_n {
        return None;
    }
    let (head_id, per_group, pg_opt) = match *expr_get(nodes, group_id)? {
        Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: h_or_q, rhs: pg_or_t } => {
            if vid_eq(pg_or_t, time_id) {
                (group_id, 1u32, None)
            } else {
                let Expr::IntLit { int_val: pgv } = *expr_get(nodes, pg_or_t)? else {
                    return None;
                };
                if pgv <= 0 || pgv > u32::MAX as i64 {
                    return None;
                }
                (h_or_q, pgv as u32, Some(pg_or_t))
            }
        },
        _ => return None,
    };
    let (query_id, time_id_h) = match_bin(nodes, head_id, BinaryOp::FloorDiv)?;
    let (pair_id2, time_id_q) = match_bin(nodes, query_id, BinaryOp::FloorDiv)?;
    if !vid_eq(time_id_h, time_id) || !vid_eq(pair_id2, pair_id) || !vid_eq(time_id_q, time_id) {
        return None;
    }
    let (mask, mask_ast, zero_w, exp_id, i_id) = match *expr_get(nodes, choice)? {
        Expr::Unary { unary_op: UnaryOp::Exp, .. } => {
            (MaskKind::Full, Ghost(MaskAst::Full), None, choice, query_id)
        },
        Expr::If { cond, then_expr, else_expr } => {
            let Expr::RealLit { real_val: zw } = *expr_get(nodes, then_expr)? else {
                return None;
            };
            if zw.m != 0 || zw.e != 0 {
                return None;
            }
            let candidate_i = match *expr_get(nodes, cond)? {
                Expr::Binary { binary_op: BinaryOp::Lt, lhs, .. } => lhs,
                Expr::Binary { binary_op: BinaryOp::Gt, rhs, .. } => rhs,
                Expr::Binary { binary_op: BinaryOp::Or, lhs, .. } => match *expr_get(nodes, lhs)? {
                    Expr::Binary { binary_op: BinaryOp::Lt, lhs: li, .. } => li,
                    Expr::Binary { binary_op: BinaryOp::Gt, rhs: ri, .. } => ri,
                    _ => return None,
                },
                _ => return None,
            };
            let (q_i, t_i) = match_bin(nodes, candidate_i, BinaryOp::Mod)?;
            if !vid_eq(q_i, query_id) || !vid_eq(t_i, time_id) {
                return None;
            }
            let (mk, ma) = match_mask_expr(nodes, cond, candidate_i, j_id)?;
            (mk, ma, Some(then_expr), else_expr, candidate_i)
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
    let Expr::Local { depth: da_d } = *expr_get(nodes, dot_acc)? else { return None };
    if da_d != 1 {
        return None;
    }
    let (q_at, k_at) = match_bin(nodes, dot_term, BinaryOp::Mul)?;
    let Expr::At { value: q_read, extent: q_ext, index: q_idx } = *expr_get(nodes, q_at)? else {
        return None;
    };
    let Expr::At { value: k_read, extent: k_ext, index: k_idx } = *expr_get(nodes, k_at)? else {
        return None;
    };
    if q_ext != o_len || k_ext != kv_len {
        return None;
    }
    let Expr::Read { buf: q_buf, index: q_coord } = *expr_get(nodes, q_read)? else { return None };
    let Expr::Read { buf: k_buf, index: k_coord } = *expr_get(nodes, k_read)? else { return None };
    let Expr::Coord { axis: qa } = *expr_get(nodes, q_coord)? else { return None };
    let Expr::Coord { axis: ka } = *expr_get(nodes, k_coord)? else { return None };
    if qa != 0 || ka != 0 {
        return None;
    }
    if match_bf16_1d_len(s, q_buf)? != o_len || match_bf16_1d_len(s, k_buf)? != kv_len {
        return None;
    }
    let (q_base, q_d) = match_bin(nodes, q_idx, BinaryOp::Add)?;
    let (k_base, k_d) = match_bin(nodes, k_idx, BinaryOp::Add)?;
    let Expr::Local { depth: qd } = *expr_get(nodes, q_d)? else { return None };
    let Expr::Local { depth: kd } = *expr_get(nodes, k_d)? else { return None };
    if qd != 0 || kd != 0 {
        return None;
    }
    let (qb_q, qb_w) = match_bin(nodes, q_base, BinaryOp::Mul)?;
    let (kb_k, kb_w) = match_bin(nodes, k_base, BinaryOp::Mul)?;
    if !vid_eq(qb_q, query_id) || !vid_eq(qb_w, feat_w) || !vid_eq(kb_k, key_id) || !vid_eq(
        kb_w,
        feat_w,
    ) {
        return None;
    }
    let row_elems = (time as u64).checked_mul(128u64)?;
    if o_len % row_elems != 0 || kv_len % row_elems != 0 {
        return None;
    }
    let heads_u64 = o_len / row_elems;
    let kv_u64 = kv_len / row_elems;
    if heads_u64 == 0 || heads_u64 > u32::MAX as u64 || kv_u64 == 0 || kv_u64 > u32::MAX as u64 {
        return None;
    }
    let heads = heads_u64 as u32;
    let kv_heads = kv_u64 as u32;
    if (kv_heads as u64).checked_mul(per_group as u64)? != heads as u64 {
        return None;
    }
    let expected_pairs = (heads as u64).checked_mul(time as u64)?.checked_mul(time as u64)?;
    if pairs != expected_pairs {
        return None;
    }
    let ghost ast = Flat1DAst {
        num_fold,
        mass_fold,
        num_step,
        num_acc,
        num_term,
        mass_step,
        mass_acc,
        mass_term,
        weight_at,
        v_at,
        choice,
        mask_ast: mask_ast@,
        zero_w,
        exp_id,
        score_id,
        dot_id,
        dot_step,
        dot_acc,
        dot_term,
        q_at,
        k_at,
        q_read,
        k_read,
        v_read,
        q_idx,
        k_idx,
        v_idx,
        q_base,
        k_base,
        v_base,
        q_d,
        k_d,
        q_coord,
        k_coord,
        v_coord,
        pair_id,
        time_id,
        query_id,
        i_id,
        j_id,
        head_id,
        group_id,
        pg_id: pg_opt,
        group_base,
        key_id,
        feat_w,
        dim_id,
        div_id,
        out_coord,
        out_w,
        out_stride,
        out_row,
        first_id,
        mass_idx,
        weight_idx,
        mass_j,
        weight_j,
        comp_id,
        key_at,
    };
    proof {
        lemma_fundamental_div_mod(o_len as int, row_elems as int);
        lemma_fundamental_div_mod(kv_len as int, row_elems as int);
        assert(o_len == (heads as u64) * (time as u64) * 128u64) by (nonlinear_arith)
            requires
                o_len as int == (row_elems as int) * (heads as int),
                row_elems as int == (time as int) * 128,
        ;
        assert(kv_len == (kv_heads as u64) * (time as u64) * 128u64) by (nonlinear_arith)
            requires
                kv_len as int == (row_elems as int) * (kv_heads as int),
                row_elems as int == (time as int) * 128,
        ;
        assert(pairs == ((heads as int) * (time as int) * (time as int)) as u64);
        assert(s.domain.buffers@[q_buf as int].shape@ =~= seq![Extent::Const { val: o_len }]);
        assert(s.domain.buffers@[k_buf as int].shape@ =~= seq![Extent::Const { val: kv_len }]);
        assert(s.domain.buffers@[v_buf as int].shape@ =~= seq![Extent::Const { val: kv_len }]);
    }
    Some(
        Flat1DMatch {
            q_buf,
            k_buf,
            v_buf,
            heads,
            kv_heads,
            per_group,
            time,
            mask,
            ast: Ghost(ast),
        },
    )
}

} // verus!
