//! 4D `[B, H, S, D]` / `[B, KV, S, D]` (`D in {64, 128}`) causal online
//! rescaled-monoid `OpSpec` descriptor, AST shape, and opaque `valid` contract.
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_domain::*;
use crate::tiled::online::spec_flat::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted as expr_w;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, BinaryOp, Expr, Extent, Mode, OpSpec, Storage, TolerancePolicy, ToleranceScale,
    UnaryOp, ValueId,
};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Extracted 4D causal online rescaled-monoid specification (`feat_dim in {64, 128}`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TcOnlineSpec {
    pub batch: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub per_group: u32,
    pub seq_len: u64,
    pub feat_dim: u32,
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub out_buf: u32,
    pub out_dtype: Storage,
    pub abs_tol: CoreDy,
    pub rel_tol: CoreDy,
    pub scale: ToleranceScale,
    pub root: ValueId,
}

/// Exact real inner product of length `len` over rows of stride `feat_dim`.
pub open spec fn tc_flat_dot_real(
    inp: &InputState,
    q_buf: int,
    k_buf: int,
    q_sh: Shape,
    k_sh: Shape,
    q_row: int,
    k_row: int,
    feat_dim: int,
    len: nat,
) -> real
    decreases len,
{
    if len == 0 {
        0real
    } else {
        let d = (len - 1) as int;
        let qv = Storage::Bf16.decode(old_bits(inp, q_buf, coord(q_sh, q_row * feat_dim + d)));
        let kv = Storage::Bf16.decode(old_bits(inp, k_buf, coord(k_sh, k_row * feat_dim + d)));
        tc_flat_dot_real(inp, q_buf, k_buf, q_sh, k_sh, q_row, k_row, feat_dim, (len - 1) as nat)
            + qv * kv
    }
}

/// Exact row-wise `Samples` for output coordinate `[b, head, i, comp]`.
pub open spec fn tc_nd_row_samples(
    s: &OpSpec,
    inp: &InputState,
    sp: &TcOnlineSpec,
    b: int,
    head: int,
    i: int,
    comp: int,
) -> Samples {
    let seq_len = sp.seq_len as int;
    let d_h = sp.feat_dim as int;
    let group = head / (sp.per_group as int);
    let q_row = (b * (sp.heads as int) + head) * seq_len + i;
    let q_sh = buffer_shape(s, inp, sp.q_buf as int);
    let k_sh = buffer_shape(s, inp, sp.k_buf as int);
    let v_sh = buffer_shape(s, inp, sp.v_buf as int);
    let inv_r = Cut::point(d_h as real).sqrt().reciprocal();
    Samples {
        scores: Seq::new(
            seq_len as nat,
            |j: int|
                {
                    let k_row = (b * (sp.kv_heads as int) + group) * seq_len + j;
                    let dot = tc_flat_dot_real(
                        inp,
                        sp.q_buf as int,
                        sp.k_buf as int,
                        q_sh,
                        k_sh,
                        q_row,
                        k_row,
                        d_h,
                        d_h as nat,
                    );
                    Cut::point(dot).mul(inv_r)
                },
        ),
        active: Seq::new(seq_len as nat, |j: int| j <= i),
        values: Seq::new(
            seq_len as nat,
            |j: int|
                {
                    let k_row = (b * (sp.kv_heads as int) + group) * seq_len + j;
                    let bits = old_bits(inp, sp.v_buf as int, coord(v_sh, k_row * d_h + comp));
                    Cut::point(Storage::Bf16.decode(bits))
                },
        ),
    }
}

/// Constant integer or matching buffer axis length node.
pub open spec fn const_or_len_ok(
    nodes: Seq<Expr>,
    id: ValueId,
    val: u64,
    buf: u32,
    axis: u32,
) -> bool {
    match node_at(nodes, id) {
        Some(Expr::IntLit { int_val }) => int_val > 0 && (int_val as u64) == val,
        Some(Expr::Length { buf: lb, axis: la }) => lb == buf && la == axis,
        _ => false,
    }
}

/// Group head expression: `Coord(1)` (when `per_group == 1`) or `Coord(1) / per_group`.
pub open spec fn group_head_ok(nodes: Seq<Expr>, id: ValueId, per_group: u32) -> bool {
    if per_group == 1 && node_at(nodes, id) == Some(Expr::Coord { axis: 1 }) {
        true
    } else {
        match node_at(nodes, id) {
            Some(Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs, rhs }) => {
                &&& node_at(nodes, lhs) == Some(Expr::Coord { axis: 1 })
                &&& node_at(nodes, rhs) == Some(Expr::IntLit { int_val: per_group as i64 })
            },
            _ => false,
        }
    }
}

/// 4D Horner index `((Coord(0) * H + hg) * S + pos) * D + comp`.
pub open spec fn idx_4d_ok(
    nodes: Seq<Expr>,
    idx_id: ValueId,
    h_dim: u32,
    seq_len: u64,
    feat_dim: u32,
    buf: u32,
    hg_ok: spec_fn(ValueId) -> bool,
    pos_ok: spec_fn(ValueId) -> bool,
    comp_ok: spec_fn(ValueId) -> bool,
) -> bool {
    match node_at(nodes, idx_id) {
        Some(Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_d, rhs: comp_id }) => {
            &&& comp_ok(comp_id)
            &&& match node_at(nodes, mul_d) {
                Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: row_id, rhs: d_lit }) => {
                    &&& const_or_len_ok(nodes, d_lit, feat_dim as u64, buf, 3)
                    &&& match node_at(nodes, row_id) {
                        Some(
                            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_s, rhs: pos_id },
                        ) => {
                            &&& pos_ok(pos_id)
                            &&& match node_at(nodes, mul_s) {
                                Some(
                                    Expr::Binary {
                                        binary_op: BinaryOp::Mul,
                                        lhs: bh_id,
                                        rhs: s_lit,
                                    },
                                ) => {
                                    &&& const_or_len_ok(nodes, s_lit, seq_len, buf, 2)
                                    &&& match node_at(nodes, bh_id) {
                                        Some(
                                            Expr::Binary {
                                                binary_op: BinaryOp::Add,
                                                lhs: mul_h,
                                                rhs: hg_id,
                                            },
                                        ) => {
                                            &&& hg_ok(hg_id)
                                            &&& match node_at(nodes, mul_h) {
                                                Some(
                                                    Expr::Binary {
                                                        binary_op: BinaryOp::Mul,
                                                        lhs: b_id,
                                                        rhs: h_lit,
                                                    },
                                                ) => {
                                                    &&& node_at(nodes, b_id) == Some(
                                                        Expr::Coord { axis: 0 },
                                                    )
                                                    &&& const_or_len_ok(
                                                        nodes,
                                                        h_lit,
                                                        h_dim as u64,
                                                        buf,
                                                        1,
                                                    )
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
                },
                _ => false,
            }
        },
        _ => false,
    }
}

/// 4D buffer shapes, storage types, ranges, and extent bounds.
pub open spec fn tc_spec_buffers_ok(s: &OpSpec, sp: &TcOnlineSpec) -> bool {
    let q_sh = seq![
        Extent::Const { val: sp.batch },
        Extent::Const { val: sp.heads as u64 },
        Extent::Const { val: sp.seq_len },
        Extent::Const { val: sp.feat_dim as u64 },
    ];
    let kv_sh = seq![
        Extent::Const { val: sp.batch },
        Extent::Const { val: sp.kv_heads as u64 },
        Extent::Const { val: sp.seq_len },
        Extent::Const { val: sp.feat_dim as u64 },
    ];
    &&& (sp.q_buf as int) < s.domain.buffers@.len()
    &&& (sp.k_buf as int) < s.domain.buffers@.len()
    &&& (sp.v_buf as int) < s.domain.buffers@.len()
    &&& (sp.out_buf as int) < s.domain.buffers@.len()
    &&& sp.out_buf != sp.q_buf && sp.out_buf != sp.k_buf && sp.out_buf != sp.v_buf
    &&& s.domain.buffers@[sp.q_buf as int].dtype == Storage::Bf16
    &&& s.domain.buffers@[sp.k_buf as int].dtype == Storage::Bf16
    &&& s.domain.buffers@[sp.v_buf as int].dtype == Storage::Bf16
    &&& s.domain.buffers@[sp.out_buf as int].dtype == sp.out_dtype
    &&& unit_range_with_zero(s.domain.buffers@[sp.q_buf as int].value_range)
    &&& unit_range_with_zero(s.domain.buffers@[sp.k_buf as int].value_range)
    &&& unit_range_with_zero(s.domain.buffers@[sp.v_buf as int].value_range)
    &&& (sp.feat_dim == 64 || sp.feat_dim == 128)
    &&& 0 < sp.batch <= u32::MAX as u64
    &&& 0 < sp.seq_len <= 4096
    &&& sp.heads > 0 && sp.kv_heads > 0 && sp.per_group > 0
    &&& sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int)
    &&& s.domain.buffers@[sp.q_buf as int].shape@ == q_sh
    &&& s.domain.buffers@[sp.k_buf as int].shape@ == kv_sh
    &&& s.domain.buffers@[sp.v_buf as int].shape@ == kv_sh
    &&& s.domain.buffers@[sp.out_buf as int].shape@ == q_sh
}

impl TcOnlineSpec {
    /// Complete structural, domain, and mathematical semantics invariant.
    #[verifier::opaque]
    pub open spec fn valid(&self, s: &OpSpec) -> bool {
        &&& spec_valid(s)
        &&& s.domain.constraints@.len() == 0
        &&& s.numerics.mode == Mode::ExactAlgebraic
        &&& s.math.outputs@.len() == 1
        &&& s.math.outputs@[0].target == self.out_buf
        &&& s.math.outputs@[0].body == self.root
        &&& s.effects.access@.len() == s.domain.buffers@.len()
        &&& s.effects.null_slot_protected@.len() == s.domain.buffers@.len()
        &&& s.effects.access@[self.out_buf as int] == Access::Out
        &&& !s.effects.null_slot_protected@[self.out_buf as int]
        &&& forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != self.out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In
        &&& (self.out_dtype is Bf16 || self.out_dtype is F32)
        &&& tc_spec_buffers_ok(s, self)
        &&& resolved_policy(s, self.out_buf as int) == Some(
            TolerancePolicy::Bounded {
                abs_tol: self.abs_tol,
                rel_tol: self.rel_tol,
                scale: self.scale,
            },
        )
        &&& real_dy(self.abs_tol) >= 0real && real_dy(self.rel_tol) >= 0real
        &&& forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> {
                &&& (forall|cs: Shape|
                    inside(buffer_shape(s, &inp, self.q_buf as int), cs) ==> {
                        let bits = #[trigger] tensor_bits(&inp, self.q_buf as int, cs);
                        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                    })
                &&& (forall|cs: Shape|
                    inside(buffer_shape(s, &inp, self.k_buf as int), cs) ==> {
                        let bits = #[trigger] tensor_bits(&inp, self.k_buf as int, cs);
                        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                    })
                &&& (forall|cs: Shape|
                    inside(buffer_shape(s, &inp, self.v_buf as int), cs) ==> {
                        let bits = #[trigger] tensor_bits(&inp, self.v_buf as int, cs);
                        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                    })
                &&& (forall|p: Shape|
                    inside(buffer_shape(s, &inp, self.out_buf as int), p) ==> {
                        let ev = #[trigger] out_expr_eval(s, &inp, p);
                        let xs = tc_nd_row_samples(s, &inp, self, p[0], p[1], p[2], p[3]);
                        let exact0 = xs.fold(0, self.seq_len as int, Cut::point(0real));
                        let y = exact0.numerator.div(exact0.mass);
                        &&& p.len() == 4
                        &&& exact0.normalized() == Some(y)
                        &&& y.wf() && y.abs().le(Cut::point(1real))
                        &&& expr_w::denotes(ev, y)
                        &&& reference_value_defined(self.out_dtype, ev)
                    })
            }
    }
}

/// Matched 4D causal weighted-mean AST node handles.
pub ghost struct TcNdAst {
    pub num_fold: ValueId,
    pub mass_fold: ValueId,
    pub s_hi_num: ValueId,
    pub s_hi_mass: ValueId,
    pub num_step: ValueId,
    pub mass_step: ValueId,
    pub num_acc: ValueId,
    pub mass_acc: ValueId,
    pub num_term: ValueId,
    pub weight_id: ValueId,
    pub zero_w: ValueId,
    pub mask_cond: ValueId,
    pub mask_gt: bool,
    pub i_coord: ValueId,
    pub j_outer: ValueId,
    pub exp_id: ValueId,
    pub score_id: ValueId,
    pub dot_id: ValueId,
    pub div_id: ValueId,
    pub dim_id: ValueId,
    pub feat_w: ValueId,
    pub dot_step: ValueId,
    pub dot_acc: ValueId,
    pub dot_term: ValueId,
    pub q_read: ValueId,
    pub q_idx: ValueId,
    pub k_read: ValueId,
    pub k_idx: ValueId,
    pub v_read: ValueId,
    pub v_idx: ValueId,
}

impl TcNdAst {
    #[verifier::opaque]
    pub open spec fn shape(self, nodes: Seq<Expr>, sp: &TcOnlineSpec) -> bool {
        &&& node_at(nodes, sp.root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: self.num_fold, rhs: self.mass_fold },
        )
        &&& match node_at(nodes, self.num_fold) {
            Some(Expr::Fold { init, lo, hi, step }) => {
                &&& step == self.num_step && hi == self.s_hi_num
                &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
                &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& const_or_len_ok(nodes, hi, sp.seq_len, sp.out_buf, 2)
            },
            _ => false,
        }
        &&& match node_at(nodes, self.mass_fold) {
            Some(Expr::Fold { init, lo, hi, step }) => {
                &&& step == self.mass_step && hi == self.s_hi_mass
                &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
                &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& const_or_len_ok(nodes, hi, sp.seq_len, sp.out_buf, 2)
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
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.mass_acc, rhs: self.weight_id },
        )
        &&& node_at(nodes, self.v_read) == Some(Expr::Read { buf: sp.v_buf, index: self.v_idx })
        &&& idx_4d_ok(
            nodes,
            self.v_idx,
            sp.kv_heads,
            sp.seq_len,
            sp.feat_dim,
            sp.v_buf,
            |x: ValueId| group_head_ok(nodes, x, sp.per_group),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 0 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Coord { axis: 3 }),
        )
        &&& node_at(nodes, self.zero_w) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
        &&& node_at(nodes, self.i_coord) == Some(Expr::Coord { axis: 2 })
        &&& node_at(nodes, self.j_outer) == Some(Expr::Local { depth: 0 })
        &&& (if self.mask_gt {
            node_at(nodes, self.mask_cond) == Some(
                Expr::Binary { binary_op: BinaryOp::Gt, lhs: self.j_outer, rhs: self.i_coord },
            )
        } else {
            node_at(nodes, self.mask_cond) == Some(
                Expr::Binary { binary_op: BinaryOp::Lt, lhs: self.i_coord, rhs: self.j_outer },
            )
        })
        &&& node_at(nodes, self.weight_id) == Some(
            Expr::If { cond: self.mask_cond, then_expr: self.zero_w, else_expr: self.exp_id },
        )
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
        &&& node_at(nodes, self.feat_w) == Some(Expr::IntLit { int_val: sp.feat_dim as i64 })
        &&& zero_fold_const(nodes, self.dot_id, self.dot_step, sp.feat_dim as i64)
        &&& node_at(nodes, self.dot_acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.dot_step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.dot_acc, rhs: self.dot_term },
        )
        &&& node_at(nodes, self.dot_term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.q_read, rhs: self.k_read },
        )
        &&& node_at(nodes, self.q_read) == Some(Expr::Read { buf: sp.q_buf, index: self.q_idx })
        &&& idx_4d_ok(
            nodes,
            self.q_idx,
            sp.heads,
            sp.seq_len,
            sp.feat_dim,
            sp.q_buf,
            |x: ValueId| node_at(nodes, x) == Some(Expr::Coord { axis: 1 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Coord { axis: 2 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 0 }),
        )
        &&& node_at(nodes, self.k_read) == Some(Expr::Read { buf: sp.k_buf, index: self.k_idx })
        &&& idx_4d_ok(
            nodes,
            self.k_idx,
            sp.kv_heads,
            sp.seq_len,
            sp.feat_dim,
            sp.k_buf,
            |x: ValueId| group_head_ok(nodes, x, sp.per_group),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 2 }),
            |x: ValueId| node_at(nodes, x) == Some(Expr::Local { depth: 0 }),
        )
    }
}

/// Bundled evaluation context keeping every proof lemma strictly `<= 6` args.
pub ghost struct TcNdEvalCtx {
    pub s: OpSpec,
    pub inp: InputState,
    pub sp: TcOnlineSpec,
    pub ast: TcNdAst,
    pub p: Shape,
}

} // verus!
