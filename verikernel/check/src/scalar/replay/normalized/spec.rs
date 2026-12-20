//! Structural matcher for grouped causal normalized weighted-sum `OpSpec`
//! graphs (`verimath_model::opspec::expr::weighted::application::grouped::score::Graph`),
//! plus the bridge from per-thread BF16 error envelopes to `output_value_ok`
//! and `quantity::agrees`.
use super::error::*;
use super::geometry::*;
use crate::scalar::guidance::Guide;
use verikernel_model::geometry::*;
use verikernel_model::launch::CoreLaunch;
use verimath_check::graph::domain::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::grouped::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::{addition, limits, ring, *};
use verimath_model::opspec::expr::inner_product::{indexed, *};
use verimath_model::opspec::expr::weighted::application::grouped::{self, score, *};
use verimath_model::opspec::expr::weighted::application::*;
use verimath_model::opspec::expr::weighted::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::{self, *};
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, BinaryOp, Expr, Extent, Mode, OpSpec, Storage, TolerancePolicy, ToleranceScale,
    UnaryOp, ValueId,
};
use verimath_model::rounding::interval::completed::codes;
use verimath_model::rounding::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn unit_range(r: Option<CoreValueRange>) -> bool {
    match r {
        Some(rng) => -1real <= real_dy(rng.lo) && real_dy(rng.hi) <= 1real,
        None => false,
    }
}

/// Verified contract projection for a two-pass shifted-exponential normalized weighted sum.
#[allow(dead_code)]
pub(super) struct MatchedSpec {
    pub geom: Geometry,
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub o_buf: u32,
    pub abs_tol: CoreDy,
    pub rel_tol: CoreDy,
    pub scale: ToleranceScale,
    pub root: ValueId,
    pub graph: Ghost<score::Graph>,
}

impl MatchedSpec {
    pub(super) open spec fn inputs(&self) -> score::Inputs {
        score::Inputs { q: self.q_buf, k: self.k_buf, v: self.v_buf }
    }

    pub(super) open spec fn valid(&self, s: &OpSpec, l: &CoreLaunch) -> bool {
        let q_len = self.geom.heads as int * self.geom.time as int * 128;
        let kv_len = self.geom.groups as int * self.geom.time as int * 128;
        &&& static_vectors(s)
        &&& self.geom.matches_launch(l)
        &&& self.geom.width == 128
        &&& 0 < self.geom.time <= 65536
        &&& real_dy(budget_dy(self.geom.time)) <= real_dy(self.abs_tol)
        &&& 0real <= real_dy(self.rel_tol)
        &&& s.numerics.mode == Mode::ExactAlgebraic
        &&& s.math.outputs@.len() == 1
        &&& s.math.outputs@[0].target == self.o_buf
        &&& s.math.outputs@[0].body == self.root
        &&& (self.o_buf as int) < s.domain.buffers@.len()
        &&& (self.q_buf as int) < s.domain.buffers@.len()
        &&& (self.k_buf as int) < s.domain.buffers@.len()
        &&& (self.v_buf as int) < s.domain.buffers@.len()
        &&& s.effects.access@.len() == s.domain.buffers@.len()
        &&& s.effects.null_slot_protected@.len() == s.domain.buffers@.len()
        &&& s.effects.access@[self.o_buf as int] == Access::Out
        &&& !s.effects.null_slot_protected@[self.o_buf as int]
        &&& forall|b: int|
            0 <= b < s.domain.buffers@.len() && b != self.o_buf as int ==> s.effects.access@[b]
                == Access::In
        &&& resolved_policy(s, self.o_buf as int) == Some(
            TolerancePolicy::Bounded {
                abs_tol: self.abs_tol,
                rel_tol: self.rel_tol,
                scale: self.scale,
            },
        )
        &&& s.domain.buffers@[self.o_buf as int].dtype == Storage::Bf16
        &&& s.domain.buffers@[self.q_buf as int].dtype == Storage::Bf16
        &&& s.domain.buffers@[self.k_buf as int].dtype == Storage::Bf16
        &&& s.domain.buffers@[self.v_buf as int].dtype == Storage::Bf16
        &&& vector_len(s, self.o_buf as int) == q_len
        &&& vector_len(s, self.q_buf as int) == q_len
        &&& vector_len(s, self.k_buf as int) == kv_len
        &&& vector_len(s, self.v_buf as int) == kv_len
        &&& unit_range(s.domain.buffers@[self.q_buf as int].value_range)
        &&& unit_range(s.domain.buffers@[self.k_buf as int].value_range)
        &&& unit_range(s.domain.buffers@[self.v_buf as int].value_range)
        &&& forall|r: Row|
            r.heads == self.geom.heads as int && r.groups == self.geom.groups as int && r.per_group
                == self.geom.per_group as i64 && r.time == self.geom.time as i64 && r.width
                == 128i64 ==> #[trigger] self.graph@.shape(
                s.math.nodes@,
                r,
                self.inputs(),
                self.root,
            )
    }
}

fn vid_eq(a: ValueId, b: ValueId) -> (ok: bool)
    ensures
        ok <==> a == b,
{
    a.node == b.node && a.output == b.output
}

fn binary_op_eq(a: BinaryOp, b: BinaryOp) -> (ok: bool)
    ensures
        ok <==> a == b,
{
    matches!(
        (a, b),
        (BinaryOp::Add, BinaryOp::Add)
            | (BinaryOp::Sub, BinaryOp::Sub)
            | (BinaryOp::Mul, BinaryOp::Mul)
            | (BinaryOp::Div, BinaryOp::Div)
            | (BinaryOp::FloorDiv, BinaryOp::FloorDiv)
            | (BinaryOp::Mod, BinaryOp::Mod)
            | (BinaryOp::Min, BinaryOp::Min)
            | (BinaryOp::Max, BinaryOp::Max)
            | (BinaryOp::Eq, BinaryOp::Eq)
            | (BinaryOp::Ne, BinaryOp::Ne)
            | (BinaryOp::Lt, BinaryOp::Lt)
            | (BinaryOp::Le, BinaryOp::Le)
            | (BinaryOp::Gt, BinaryOp::Gt)
            | (BinaryOp::Ge, BinaryOp::Ge)
            | (BinaryOp::And, BinaryOp::And)
            | (BinaryOp::Or, BinaryOp::Or)
    )
}

fn expr_at(nodes: &Vec<Expr>, id: ValueId) -> (out: Option<&Expr>)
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

fn check_zero_dy(d: CoreDy) -> (ok: bool)
    ensures
        ok ==> d == (CoreDy { m: 0, e: 0 }),
{
    d.m == 0 && d.e == 0
}

fn check_unit_range(r: Option<CoreValueRange>) -> (ok: bool)
    ensures
        ok ==> unit_range(r),
{
    let Some(rng) = r else { return false };
    let neg_one = CoreDy { m: -1, e: 0 };
    let pos_one = CoreDy { m: 1, e: 0 };
    if !dy_le(neg_one, rng.lo) || !dy_le(rng.hi, pos_one) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(neg_one);
        lemma_dy_to_rat_wf(pos_one);
        lemma_dy_to_rat_wf(rng.lo);
        lemma_dy_to_rat_wf(rng.hi);
        lemma_dy_to_rat_def(neg_one);
        lemma_dy_to_rat_def(pos_one);
        lemma_dy_to_rat_def(rng.lo);
        lemma_dy_to_rat_def(rng.hi);
        lemma_rat_compare(dy_to_rat(neg_one), dy_to_rat(rng.lo));
        lemma_rat_compare(dy_to_rat(rng.hi), dy_to_rat(pos_one));
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power::pow(2, 0) == 1);
        assert(dy_to_rat(neg_one) == verimath_model::SpecRat { num: -1, den: 1 });
        assert(dy_to_rat(pos_one) == verimath_model::SpecRat { num: 1, den: 1 });
        assert(real_dy(neg_one) == -1real && real_dy(pos_one) == 1real) by (nonlinear_arith)
            requires
                real_dy(neg_one) == (-1real) / 1real,
                real_dy(pos_one) == 1real / 1real,
        ;
    }
    true
}

fn match_binary(nodes: &Vec<Expr>, id: ValueId, op: BinaryOp) -> (out: Option<(ValueId, ValueId)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> binary(nodes@, id, op, out->Some_0.0, out->Some_0.1),
{
    let Expr::Binary { binary_op, lhs, rhs } = *expr_at(nodes, id)? else { return None };
    if binary_op_eq(binary_op, op) {
        Some((lhs, rhs))
    } else {
        None
    }
}

fn match_zero_fold(nodes: &Vec<Expr>, id: ValueId) -> (out: Option<(ValueId, i64)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> score::zero_fold(nodes@, id, out->Some_0.0, out->Some_0.1),
{
    let Expr::Fold { init, lo, hi, step } = *expr_at(nodes, id)? else { return None };
    let Expr::RealLit { real_val } = *expr_at(nodes, init)? else { return None };
    if !check_zero_dy(real_val) {
        return None;
    }
    let Expr::IntLit { int_val: lo_v } = *expr_at(nodes, lo)? else { return None };
    let Expr::IntLit { int_val: hi_v } = *expr_at(nodes, hi)? else { return None };
    if lo_v != 0 {
        return None;
    }
    Some((step, hi_v))
}

fn match_sum_step(nodes: &Vec<Expr>, step: ValueId) -> (out: Option<(ValueId, ValueId)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> (Sum { step, acc: out->Some_0.0, term: out->Some_0.1 }).shape(nodes@),
{
    let (acc, term) = match_binary(nodes, step, BinaryOp::Add)?;
    let Expr::Local { depth } = *expr_at(nodes, acc)? else { return None };
    if depth != 1 {
        return None;
    }
    Some((acc, term))
}

fn match_row_read(
    nodes: &Vec<Expr>,
    leaf: ValueId,
    expected_base: ValueId,
    expected_len: u64,
) -> (out: Option<(u32, Ghost<indexed::RowRead>)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> {
            let (buf, rr) = out->Some_0;
            &&& rr@.base == expected_base
            &&& forall|base_idx: int| #[trigger]
                rr@.shape(
                    nodes@,
                    leaf,
                    indexed::Row { buffer: buf, length: expected_len, base: base_idx },
                )
        },
{
    let Expr::At { value: read, extent, index } = *expr_at(nodes, leaf)? else { return None };
    if extent != expected_len {
        return None;
    }
    let Expr::Read { buf, index: coord } = *expr_at(nodes, read)? else { return None };
    let Expr::Coord { axis } = *expr_at(nodes, coord)? else { return None };
    if axis != 0 {
        return None;
    }
    let (base, feature) = match_binary(nodes, index, BinaryOp::Add)?;
    if !vid_eq(base, expected_base) {
        return None;
    }
    let Expr::Local { depth } = *expr_at(nodes, feature)? else { return None };
    if depth != 0 {
        return None;
    }
    let ghost rr = indexed::RowRead { read, coord, index, base, feature };
    Some((buf, Ghost(rr)))
}

fn match_bf16_vec_len(s: &OpSpec, buf: u32) -> (out: Option<u64>)
    requires
        static_vectors(s),
    ensures
        out is Some ==> (buf as int) < s.domain.buffers@.len()
            && s.domain.buffers@[buf as int].dtype == Storage::Bf16 && vector_len(s, buf as int)
            == out->Some_0 as int,
{
    let bi = buf as usize;
    if bi >= s.domain.buffers.len() {
        return None;
    }
    let decl = &s.domain.buffers[bi];
    if !matches!(decl.dtype, Storage::Bf16) || decl.shape.len() != 1 {
        return None;
    }
    let Extent::Const { val } = decl.shape[0] else { return None };
    proof {
        assert(vector_buffer(&s.domain.buffers@[bi as int]));
        assert(vector_len(s, bi as int) == val as int);
    }
    Some(val)
}

/// Match `s` and `l` to a grouped causal normalized weighted-sum contract in O(1) time.
pub(super) fn match_spec(s: &OpSpec, l: &CoreLaunch, guide: &mut Guide) -> (out: Option<
    MatchedSpec,
>)
    requires
        static_vectors(s),
        graph_ordered(s.math.nodes@),
        grid_geometry(l),
        old(guide).sound(s),
    ensures
        final(guide).sound(s),
        out is Some ==> out->Some_0.valid(s, l),
{
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic) || s.math.outputs.len() != 1 {
        return None;
    }
    let n_bufs = s.domain.buffers.len();
    if s.effects.access.len() != n_bufs || s.effects.null_slot_protected.len() != n_bufs
        || s.numerics.output_tolerance.len() != n_bufs {
        return None;
    }
    let out_decl = &s.math.outputs[0];
    let o_buf = out_decl.target;
    let root = out_decl.body;
    let o_len = match_bf16_vec_len(s, o_buf)?;
    if !matches!(s.effects.access[o_buf as usize], Access::Out)
        || s.effects.null_slot_protected[o_buf as usize] {
        return None;
    }
    let mut bi: usize = 0;
    while bi < n_bufs
        invariant
            guide.sound(s),
            bi <= n_bufs == s.domain.buffers@.len() == s.effects.access@.len(),
            forall|j: int| 0 <= j < bi && j != o_buf as int ==> s.effects.access@[j] == Access::In,
        decreases n_bufs - bi,
    {
        if bi != o_buf as usize && !matches!(s.effects.access[bi], Access::In) {
            return None;
        }
        bi += 1;
    }

    let policy = match s.numerics.output_tolerance[o_buf as usize] {
        Some(p) => p,
        None => match s.numerics.default_tolerance {
            Some(p) => p,
            None => return None,
        },
    };
    let TolerancePolicy::Bounded { abs_tol, rel_tol, scale } = policy else { return None };
    let zero_dy = CoreDy { m: 0, e: 0 };
    if !dy_le(zero_dy, rel_tol) {
        return None;
    }
    proof {
        lemma_dy_to_rat_wf(zero_dy);
        lemma_dy_to_rat_wf(rel_tol);
        lemma_dy_to_rat_def(zero_dy);
        lemma_dy_to_rat_def(rel_tol);
        lemma_rat_compare(dy_to_rat(zero_dy), dy_to_rat(rel_tol));
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power::pow(2, 0) == 1);
        assert(dy_to_rat(zero_dy) == verimath_model::SpecRat { num: 0, den: 1 });
        assert(real_dy(zero_dy) == 0real) by (nonlinear_arith)
            requires
                real_dy(zero_dy) == 0real / 1real,
        ;
    }

    let nodes = &s.math.nodes;
    let (numerator, mass) = match_binary(nodes, root, BinaryOp::Div)?;
    let (num_step, time_n) = match_zero_fold(nodes, numerator)?;
    let (mass_step, time_m) = match_zero_fold(nodes, mass)?;
    if time_n != time_m || time_n <= 0 || time_n > 65536 {
        return None;
    }
    let time = time_n as u32;
    if !budget_sufficient(time, abs_tol) {
        return None;
    }
    let (mass_acc, mass_term) = match_sum_step(nodes, mass_step)?;
    let (num_acc, num_term) = match_sum_step(nodes, num_step)?;
    let (weight_id, value_id) = match_binary(nodes, num_term, BinaryOp::Mul)?;

    let Expr::At { value: choice_m, extent: pairs_ext, index: mass_index } = *expr_at(
        nodes,
        mass_term,
    )? else {
        return None;
    };
    let Expr::At { value: choice_w, extent: pairs_ext2, index: weight_index } = *expr_at(
        nodes,
        weight_id,
    )? else {
        return None;
    };
    if !vid_eq(choice_m, choice_w) || pairs_ext != pairs_ext2 {
        return None;
    }
    let choice = choice_m;
    let Expr::If { cond: mask, then_expr: zero_w, else_expr: exp_id } = *expr_at(
        nodes,
        choice,
    )? else {
        return None;
    };
    let Expr::RealLit { real_val: zw_val } = *expr_at(nodes, zero_w)? else { return None };
    if !check_zero_dy(zw_val) {
        return None;
    }
    let Expr::Unary { unary_op: UnaryOp::Exp, arg: score_id } = *expr_at(nodes, exp_id)? else {
        return None;
    };

    let Expr::At { value: v_read, extent: kv_len, index: value_index } = *expr_at(
        nodes,
        value_id,
    )? else {
        return None;
    };
    let Expr::Read { buf: v_buf, index: v_coord } = *expr_at(nodes, v_read)? else { return None };
    let Expr::Coord { axis: v_axis } = *expr_at(nodes, v_coord)? else { return None };
    if v_axis != 0 || match_bf16_vec_len(s, v_buf)? != kv_len {
        return None;
    }
    // Match score = dot / sqrt(to_real(feature_width))

    let (dot_id, divisor_id) = match_binary(nodes, score_id, BinaryOp::Div)?;
    let Expr::Unary { unary_op: UnaryOp::Sqrt, arg: dim_id } = *expr_at(nodes, divisor_id)? else {
        return None;
    };
    let Expr::Unary { unary_op: UnaryOp::ToReal, arg: feat_w_id } = *expr_at(nodes, dim_id)? else {
        return None;
    };
    let Expr::IntLit { int_val: feat_w } = *expr_at(nodes, feat_w_id)? else { return None };
    if feat_w != 128 {
        return None;
    }
    let (prod_step, dot_w) = match_zero_fold(nodes, dot_id)?;
    if dot_w != 128 {
        return None;
    }
    let (prod_acc, prod_term) = match_sum_step(nodes, prod_step)?;
    let (prod_lhs, prod_rhs) = match_binary(nodes, prod_term, BinaryOp::Mul)?;

    // Match producer coordinate indices
    let (i_id, j_id) = match_binary(nodes, mask, BinaryOp::Lt)?;
    let (query_id, time_id_i) = match_binary(nodes, i_id, BinaryOp::Mod)?;
    let (pair_id, time_id_j) = match_binary(nodes, j_id, BinaryOp::Mod)?;
    let (pair_id2, time_id_q) = match_binary(nodes, query_id, BinaryOp::FloorDiv)?;
    if !vid_eq(pair_id, pair_id2) || !vid_eq(time_id_i, time_id_j) || !vid_eq(
        time_id_i,
        time_id_q,
    ) {
        return None;
    }
    let Expr::Coord { axis: pair_ax } = *expr_at(nodes, pair_id)? else { return None };
    let Expr::IntLit { int_val: t_lit } = *expr_at(nodes, time_id_i)? else { return None };
    if pair_ax != 0 || t_lit != time_n {
        return None;
    }
    let (value_base_id, comp_id) = match_binary(nodes, value_index, BinaryOp::Add)?;
    let (key_at_id, width_id) = match_binary(nodes, value_base_id, BinaryOp::Mul)?;
    let Expr::At { value: key_id, extent: key_ext, index: key_at_idx } = *expr_at(
        nodes,
        key_at_id,
    )? else {
        return None;
    };
    if key_ext != pairs_ext || !vid_eq(key_at_idx, weight_index) {
        return None;
    }
    let (group_base_id, j_id2) = match_binary(nodes, key_id, BinaryOp::Add)?;
    let (group_id, time_id_g) = match_binary(nodes, group_base_id, BinaryOp::Mul)?;
    if !vid_eq(j_id2, j_id) || !vid_eq(time_id_g, time_id_i) {
        return None;
    }
    let (head_id, pg_id) = match_binary(nodes, group_id, BinaryOp::FloorDiv)?;
    let (query_id2, time_id_h) = match_binary(nodes, head_id, BinaryOp::FloorDiv)?;
    if !vid_eq(query_id2, query_id) || !vid_eq(time_id_h, time_id_i) {
        return None;
    }
    let Expr::IntLit { int_val: pg_lit } = *expr_at(nodes, pg_id)? else { return None };
    if pg_lit <= 0 || pg_lit > 2_147_483_647 {
        return None;
    }
    let per_group = pg_lit as u32;

    // Match consumer output coordinate indices
    let (out_id, width_id2) = match_binary(nodes, comp_id, BinaryOp::Mod)?;
    if !vid_eq(width_id, width_id2) {
        return None;
    }
    let Expr::Coord { axis: out_ax } = *expr_at(nodes, out_id)? else { return None };
    let Expr::IntLit { int_val: w_lit } = *expr_at(nodes, width_id)? else { return None };
    if out_ax != 0 || w_lit != 128 {
        return None;
    }
    let (first_id, mass_local) = match_binary(nodes, mass_index, BinaryOp::Add)?;
    let (first_id2, weight_local) = match_binary(nodes, weight_index, BinaryOp::Add)?;
    if !vid_eq(first_id, first_id2) {
        return None;
    }
    let Expr::Local { depth: ml_d } = *expr_at(nodes, mass_local)? else { return None };
    let Expr::Local { depth: wl_d } = *expr_at(nodes, weight_local)? else { return None };
    if ml_d != 0 || wl_d != 0 {
        return None;
    }
    let (row_id, stride_id) = match_binary(nodes, first_id, BinaryOp::Mul)?;
    let (out_id2, width_id3) = match_binary(nodes, row_id, BinaryOp::FloorDiv)?;
    let Expr::IntLit { int_val: stride_lit } = *expr_at(nodes, stride_id)? else { return None };
    if !vid_eq(out_id2, out_id) || !vid_eq(width_id3, width_id) || stride_lit != time_n {
        return None;
    }
    // Match query_base, key_base, and Q/K row reads

    let Expr::At { index: q_idx_id, .. } = *expr_at(nodes, prod_lhs)? else { return None };
    let Expr::At { index: k_idx_id, .. } = *expr_at(nodes, prod_rhs)? else { return None };
    let (query_base_id, _) = match_binary(nodes, q_idx_id, BinaryOp::Add)?;
    let (key_base_id, _) = match_binary(nodes, k_idx_id, BinaryOp::Add)?;
    let (qb_q, qb_w) = match_binary(nodes, query_base_id, BinaryOp::Mul)?;
    let (kb_k, kb_w) = match_binary(nodes, key_base_id, BinaryOp::Mul)?;
    if !vid_eq(qb_q, query_id) || !vid_eq(qb_w, feat_w_id) || !vid_eq(kb_k, key_id) || !vid_eq(
        kb_w,
        feat_w_id,
    ) {
        return None;
    }
    let (q_buf, left_rr) = match_row_read(nodes, prod_lhs, query_base_id, o_len)?;
    let (k_buf, right_rr) = match_row_read(nodes, prod_rhs, key_base_id, kv_len)?;
    if match_bf16_vec_len(s, q_buf)? != o_len || match_bf16_vec_len(s, k_buf)? != kv_len {
        return None;
    }
    // Check input value ranges are within [-1, 1]

    if !check_unit_range(s.domain.buffers[q_buf as usize].value_range) || !check_unit_range(
        s.domain.buffers[k_buf as usize].value_range,
    ) || !check_unit_range(s.domain.buffers[v_buf as usize].value_range) {
        return None;
    }
    // Derive heads and groups from o_len, kv_len, time, per_group, and validate Geometry

    let row_elems = (time as u64).checked_mul(128u64)?;
    if o_len % row_elems != 0 || kv_len % row_elems != 0 {
        return None;
    }
    let heads_u64 = o_len / row_elems;
    let groups_u64 = kv_len / row_elems;
    if heads_u64 == 0 || heads_u64 > u32::MAX as u64 || groups_u64 == 0 || groups_u64
        > u32::MAX as u64 {
        return None;
    }
    let heads = heads_u64 as u32;
    let groups = groups_u64 as u32;
    if (groups as u64).checked_mul(per_group as u64)? != heads as u64 {
        return None;
    }
    let expected_pairs = (heads as u64).checked_mul(time as u64)?.checked_mul(time as u64)?;
    if pairs_ext != expected_pairs {
        return None;
    }
    let geom = Geometry::check(heads, groups, time, 128, l)?;

    let _ = guide.record_scoped_hint(s, root);

    let ghost g = score::Graph {
        ids: Indices {
            pair: pair_id,
            time: time_id_i,
            per_group: pg_id,
            query: query_id,
            i: i_id,
            j: j_id,
            head: head_id,
            group: group_id,
            group_base: group_base_id,
            key: key_id,
            feature_width: feat_w_id,
            query_base: query_base_id,
            key_base: key_base_id,
            output: out_id,
            width: width_id,
            stride: stride_id,
            row: row_id,
            first: first_id,
            mass_local,
            weight_local,
            component: comp_id,
            key_at: key_at_id,
            value_base: value_base_id,
        },
        apps: Applications {
            sums: Sums {
                mass: Sum { step: mass_step, acc: mass_acc, term: mass_term },
                numerator: Sum { step: num_step, acc: num_acc, term: num_term },
                weight: weight_id,
                value: value_id,
            },
            mass_index,
            weight_index,
            choice,
            mask,
            zero: zero_w,
            exp: exp_id,
            score: score_id,
            value_index,
            read: v_read,
            coord: v_coord,
        },
        product: indexed::IndexedProduct {
            product: ProductSum {
                sum: Sum { step: prod_step, acc: prod_acc, term: prod_term },
                lhs: prod_lhs,
                rhs: prod_rhs,
            },
            left: left_rr@,
            right: right_rr@,
        },
        dot: dot_id,
        dimension: dim_id,
        divisor: divisor_id,
        mass,
        numerator,
    };

    let ms = MatchedSpec {
        geom,
        q_buf,
        k_buf,
        v_buf,
        o_buf,
        abs_tol,
        rel_tol,
        scale,
        root,
        graph: Ghost(g),
    };
    proof {
        assert(o_len as int == heads as int * time as int * 128) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(o_len as int, row_elems as int);
            assert(o_len as int == heads as int * time as int * 128) by (nonlinear_arith)
                requires
                    o_len as int == row_elems as int * (heads as int),
                    row_elems as int == (time as int) * 128,
            ;
        }
        assert(kv_len as int == groups as int * time as int * 128) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(kv_len as int, row_elems as int);
            assert(kv_len as int == groups as int * time as int * 128) by (nonlinear_arith)
                requires
                    kv_len as int == row_elems as int * (groups as int),
                    row_elems as int == (time as int) * 128,
            ;
        }
        assert(pairs_ext as int == heads as int * time as int * time as int) by (nonlinear_arith)
            requires
                pairs_ext == expected_pairs,
                expected_pairs as int == ((heads as int * time as int) * time as int),
        ;
        assert(geom.per_group == per_group) by (nonlinear_arith)
            requires
                groups > 0,
                (groups as int) * (per_group as int) == heads as int,
                (groups as int) * (geom.per_group as int) == heads as int,
        ;
        assert forall|r: Row|
            r.heads == geom.heads as int && r.groups == geom.groups as int && r.per_group
                == geom.per_group as i64 && r.time == geom.time as i64 && r.width
                == 128i64 implies #[trigger] g.shape(s.math.nodes@, r, ms.inputs(), root) by {
            assert(g.apps.shape(s.math.nodes@, r.sources(v_buf)));
            assert(g.ids.shape(s.math.nodes@, r, g.apps, v_buf));
            assert(g.product.left.shape(s.math.nodes@, prod_lhs, ms.inputs().query(r)));
            assert(g.product.right.shape(s.math.nodes@, prod_rhs, ms.inputs().key(r, 0)));
            assert(g.producer(s.math.nodes@, r, ms.inputs()));
        }
        assert(ms.valid(s, l));
    }
    Some(ms)
}

/// Prove reference output definedness for any single row without assuming `spec_valid`.
pub(super) proof fn lemma_row_defined(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    t: nat,
)
    requires
        ms.valid(s, l),
        domain_assumptions(s, inp),
        t < grid_threads(l),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let ref_v = eval_expr(s, inp, seq![r.output], Seq::empty(), &ms.root);
            reference_value_defined(Storage::Bf16, ref_v)
        }),
{
    lemma_thread_row(ms.geom, l, t);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let inp_b = ms.inputs();
    lemma_vector_shape(s, inp, ms.q_buf as int);
    lemma_vector_shape(s, inp, ms.k_buf as int);
    lemma_vector_shape(s, inp, ms.v_buf as int);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    assert(score::input(e, ms.q_buf, r.heads * r.time * r.width));
    assert(score::input(e, ms.k_buf, r.groups * r.time * r.width));
    assert(score::input(e, ms.v_buf, r.groups * r.time * r.width));
    lemma_point(0real);
    verimath_check::model_proofs::opspec::score::lemma_reference(
        s,
        inp,
        0,
        r,
        inp_b,
        ms.graph@,
        Cut::point(0real),
    );
}

proof fn lemma_bf16_unit_castable(y: Cut, ref_v: Value)
    requires
        denotes(ref_v, y),
        y.abs().le(Cut::point(1real)),
    ensures
        reference_finite_storable(Storage::Bf16, ref_v),
{
    lemma2_to64();
    lemma_scale(119);
    lemma_scale(128);
    lemma_pow2_adds(9, 119);
    lemma_pow2_strictly_increases(10, 119);
    let p9 = pow2(9) as real;
    let p119 = pow2(119) as real;
    let p128 = pow2(128) as real;
    assert(p9 == 512real && p128 == p9 * p119);
    let hi = two(128) - two(119);
    assert(hi == 511real * p119 && 1real < hi) by (nonlinear_arith)
        requires
            two(128) == p128,
            two(119) == p119,
            p9 == 512real,
            p128 == p9 * p119,
            p119 > 1024real,
            hi == two(128) - two(119),
    ;
    verimath_check::model_proofs::analysis::quotient::lemma_abs(y);
    verimath_check::model_proofs::analysis::addition::lemma_neg(y);
    lemma_point(1real);
    lemma_point(-1real);
    assert(y.le(Cut::point(1real))) by {
        assert(y.le(y.abs()));
    }
    assert(y.neg().le(Cut::point(1real))) by {
        assert(y.neg().le(y.abs()));
    }
    assert(y.below(hi)) by {
        assert(!Cut::point(1real).above(1real));
        assert(!y.above(1real));
        assert(1real < hi);
    }
    assert(y.above(-hi)) by {
        assert(!Cut::point(1real).above(1real));
        assert(!y.neg().above(1real));
        verimath_check::model_proofs::analysis::addition::lemma_neg_order(y, 1real);
        assert(!y.below(-1real));
        if !y.above(-hi) {
            assert(-hi < -1real);
            assert(y.below(-1real));
        }
    }
    assert(codes::castable(Storage::Bf16, y));
    match ref_v {
        Value::Real(n) => {
            verimath_check::model_proofs::analysis::quotient::lemma_abs_point(n.x);
            verimath_check::model_proofs::analysis::limits::lemma_point_order(abs(n.x), 1real);
            assert(Storage::Bf16.castable(n.x));
        },
        Value::Completed(q) => {},
        _ => {},
    }
}

proof fn lemma_value_within_bounded(
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
    obs: real,
    y: Cut,
    ref_v: Value,
)
    requires
        0real <= real_dy(rel_tol),
        denotes(ref_v, y),
        Cut::point(obs).sub(y).abs().le(Cut::point(real_dy(abs_tol))),
    ensures
        value_within(&TolerancePolicy::Bounded { abs_tol, rel_tol, scale }, obs, ref_v),
{
    let policy = TolerancePolicy::Bounded { abs_tol, rel_tol, scale };
    let q = quantity::Quantity::read(ref_v)->Some_0;
    let sc = match scale {
        ToleranceScale::Exact => q.x.abs(),
        ToleranceScale::Magnitude => q.mag,
    };
    verimath_check::model_proofs::analysis::quotient::lemma_abs(q.x);
    assert(sc.wf() && sc.nonnegative());
    lemma_point(0real);
    lemma_point(real_dy(abs_tol));
    lemma_point(real_dy(rel_tol));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, real_dy(rel_tol));
    verimath_check::model_proofs::analysis::ring::lemma_mul(Cut::point(real_dy(rel_tol)), sc);
    verimath_check::model_proofs::analysis::ring::lemma_mul_zero(sc);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(
        Cut::point(0real),
        Cut::point(real_dy(rel_tol)),
        sc,
    );
    let rel_term = Cut::point(real_dy(rel_tol)).mul(sc);
    assert(rel_term.nonnegative());
    let abs_c = Cut::point(real_dy(abs_tol));
    verimath_check::model_proofs::analysis::addition::lemma_add_zero(abs_c);
    verimath_check::model_proofs::analysis::addition::lemma_add(abs_c, rel_term);
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        Cut::point(0real),
        rel_term,
        abs_c,
    );
    verimath_check::model_proofs::analysis::addition::lemma_add(Cut::point(0real), abs_c);
    verimath_check::model_proofs::analysis::addition::lemma_add(rel_term, abs_c);
    assert(abs_c.le(abs_c.add(rel_term)));
    match ref_v {
        Value::Completed(qc) => {
            assert(qc == q);
            assert(qc.within(&policy, obs));
        },
        Value::Real(n) => {
            let s_real = match scale {
                ToleranceScale::Exact => abs(n.x),
                ToleranceScale::Magnitude => n.mag,
            };
            assert(0real <= real_dy(rel_tol) * s_real) by (nonlinear_arith)
                requires
                    0real <= real_dy(rel_tol),
                    0real <= s_real,
            ;
            verimath_check::model_proofs::analysis::addition::lemma_add_points(n.x, 0real);
            verimath_check::model_proofs::analysis::addition::lemma_add_points(obs, -n.x);
            assert(Cut::point(obs).sub(Cut::point(n.x)) == Cut::point(obs - n.x));
            verimath_check::model_proofs::analysis::quotient::lemma_abs_point(obs - n.x);
            verimath_check::model_proofs::analysis::limits::lemma_point_order(
                abs(obs - n.x),
                real_dy(abs_tol),
            );
            assert(tolerance_holds(&policy, obs, n));
        },
        _ => {},
    }
    assert(value_within(&policy, obs, ref_v));
}

/// Bridge per-row reference evaluation + BF16 error bound to both `agrees` and `output_value_ok`.
pub(super) proof fn lemma_row_satisfied(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    exec: &Execution,
    t: nat,
    b_word: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        input_valid(s, inp),
        t < grid_threads(l),
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& (exec.bits)(ms.o_buf, seq![r.output]) == b_word
            &&& Storage::Bf16.finite(b_word)
            &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                Cut::point(real_dy(ms.abs_tol)),
            )
        }),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let ref_v = eval_expr(s, inp, seq![r.output], Seq::empty(), &ms.root);
            &&& reference_value_defined(Storage::Bf16, ref_v)
            &&& quantity::agrees(ref_v, Some(y))
            &&& output_value_ok(s, inp, exec, ms.o_buf as int, seq![r.output], &ms.root)
        }),
{
    hide(spec_valid);
    lemma_thread_row(ms.geom, l, t);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let inp_b = ms.inputs();
    lemma_vector_shape(s, inp, ms.q_buf as int);
    lemma_vector_shape(s, inp, ms.k_buf as int);
    lemma_vector_shape(s, inp, ms.v_buf as int);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    assert(score::input(e, ms.q_buf, r.heads * r.time * r.width));
    assert(score::input(e, ms.k_buf, r.groups * r.time * r.width));
    assert(score::input(e, ms.v_buf, r.groups * r.time * r.width));

    lemma_point(0real);
    lemma_point(1real);
    verimath_check::model_proofs::opspec::score::lemma_reference(
        s,
        inp,
        0,
        r,
        inp_b,
        ms.graph@,
        Cut::point(0real),
    );

    let xs = inp_b.samples(e, r);
    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let ref_v = eval_expr(s, inp, seq![r.output], Seq::empty(), &ms.root);
    assert(denotes(ref_v, y));
    assert(quantity::agrees(ref_v, Some(y))) by {
        match ref_v {
            Value::Real(n) => {},
            Value::Completed(q) => {},
            _ => {},
        }
    }

    assert forall|j: int| 0 <= j < r.time && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        lemma_domains(r, j, 0);
        let pos = r.position(j);
        lemma_vector_index(s, inp, ms.v_buf as int, pos);
        lemma_vector_range(s, inp, ms.v_buf as int, pos);
        let vv = Storage::Bf16.decode(semantics::old_bits(inp, ms.v_buf as int, seq![pos]));
        assert(-1real <= vv <= 1real);
        verimath_check::model_proofs::analysis::quotient::lemma_abs_point(vv);
        verimath_check::model_proofs::analysis::limits::lemma_point_order(abs(vv), 1real);
    }
    verimath_check::model_proofs::analysis::weighted_range::lemma_fold_bound(
        xs,
        0,
        ms.geom.time as int,
        Cut::point(0real),
        Cut::point(1real),
    );
    assert(y.abs().le(Cut::point(1real)));

    lemma_bf16_unit_castable(y, ref_v);
    lemma_value_within_bounded(
        ms.abs_tol,
        ms.rel_tol,
        ms.scale,
        Storage::Bf16.decode(b_word),
        y,
        ref_v,
    );
}

} // verus!
