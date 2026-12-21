//! Rank-polymorphic Horner indexing, tensor contraction exact real/cut sums,
//! and `OpSpec` expression evaluation lemmas supporting arbitrary `rank >= 2`,
//! arbitrary buffer IDs, `Expr::Fold` / `Expr::Reduce(Sum)`, and composable epilogues.
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, BinaryOp, DimBound, Expr, Extent, Mode, OpSpec, ReduceKind, Sort, Storage,
    TolerancePolicy, ToleranceScale, ValueId,
};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Symbolic or concrete dimension descriptor extracted from an `OpSpec`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DimSource {
    Const(u64),
    Sym { dim_id: u32, min: u64, max: u64, multiple_of: u64 },
}

impl DimSource {
    pub open spec fn eval(self, inp: &InputState) -> int {
        match self {
            DimSource::Const(v) => v as int,
            DimSource::Sym { dim_id, .. } => (inp.dims)(dim_id),
        }
    }

    pub open spec fn min_val(self) -> u64 {
        match self {
            DimSource::Const(v) => v,
            DimSource::Sym { min, .. } => min,
        }
    }

    pub open spec fn max_val(self) -> u64 {
        match self {
            DimSource::Const(v) => v,
            DimSource::Sym { max, .. } => max,
        }
    }

    pub open spec fn multiple(self) -> u64 {
        match self {
            DimSource::Const(v) => v,
            DimSource::Sym { multiple_of, .. } => multiple_of,
        }
    }

    pub fn max_u64(self) -> (v: u64)
        ensures
            v == self.max_val(),
    {
        match self {
            DimSource::Const(v) => v,
            DimSource::Sym { max, .. } => max,
        }
    }

    pub fn min_u64(self) -> (v: u64)
        ensures
            v == self.min_val(),
    {
        match self {
            DimSource::Const(v) => v,
            DimSource::Sym { min, .. } => min,
        }
    }

    pub fn multiple_u64(self) -> (v: u64)
        ensures
            v == self.multiple(),
    {
        match self {
            DimSource::Const(v) => v,
            DimSource::Sym { multiple_of, .. } => multiple_of,
        }
    }

    pub open spec fn matches_extent(self, ext: Extent) -> bool {
        match self {
            DimSource::Const(v) => ext == (Extent::Const { val: v }),
            DimSource::Sym { dim_id, .. } => ext == (Extent::Dim { dim_id }),
        }
    }

    pub open spec fn valid_in(self, dims: Seq<DimBound>) -> bool {
        match self {
            DimSource::Const(v) => 0 < v && v <= u32::MAX,
            DimSource::Sym { dim_id, min, max, multiple_of } => {
                &&& (dim_id as int) < dims.len()
                &&& dims[dim_id as int] == (DimBound { min, max, multiple_of })
                &&& 0 < min && min <= max && max <= u32::MAX && multiple_of > 0
            },
        }
    }
}

/// Composable elementwise epilogue applied to a tensor contraction reduction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EpilogueOp {
    Identity,
    Scale { factor: CoreDy },
}

impl EpilogueOp {
    pub open spec fn apply_real(self, x: real) -> real {
        match self {
            EpilogueOp::Identity => x,
            EpilogueOp::Scale { factor } => real_dy(factor) * x,
        }
    }

    pub open spec fn apply_cut(self, c: Cut) -> Cut {
        match self {
            EpilogueOp::Identity => c,
            EpilogueOp::Scale { factor } => Cut::point(real_dy(factor)).mul(c),
        }
    }
}

/// Rank-polymorphic, buffer-ID-agnostic, epilogue-composable contraction spec:
/// `LHS: [B.., M, K]` BF16 In, `RHS: [B.., N, K]` BF16 In, `OUT: [B.., M, N]` BF16|F32 Out,
/// `OUT[b.., r, c] = epilogue(sum_{k=0..K-1} LHS[b.., r, k] * RHS[b.., c, k])`.
#[derive(Debug, PartialEq, Eq)]
pub struct ContractionSpec {
    pub lhs_buf: u32,
    pub rhs_buf: u32,
    pub out_buf: u32,
    pub batch_dims: Vec<DimSource>,
    pub m_dim: DimSource,
    pub n_dim: DimSource,
    pub k_dim: DimSource,
    pub out_dtype: Storage,
    pub bound_lhs: CoreDy,
    pub bound_rhs: CoreDy,
    pub epilogue: EpilogueOp,
    pub abs_tol: CoreDy,
    pub rel_tol: CoreDy,
    pub scale: ToleranceScale,
}

/// Triggerable wrapper for tensor element bits at arbitrary coordinates.
pub open spec fn tensor_bits(inp: &InputState, bid: int, coords: Shape) -> int {
    old_bits(inp, bid, coords)
}

/// Triggerable wrapper for output expression evaluation at arbitrary coordinates.
pub open spec fn out_expr_eval(s: &OpSpec, inp: &InputState, coords: Shape) -> Value {
    eval_expr(s, inp, coords, Seq::empty(), &s.math.outputs@[0].body)
}

/// Evaluate a sequence of `DimSource`s under `inp`.
pub open spec fn eval_dims(ds: Seq<DimSource>, inp: &InputState) -> Shape {
    Seq::new(ds.len(), |i: int| ds[i].eval(inp))
}

/// Exact partial inner product `sum_{kk=0..k_end-1} LHS[batch.., r, kk] * RHS[batch.., c, kk]`.
pub open spec fn contraction_exact_real(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    batch: Shape,
    row: int,
    col: int,
    k_end: nat,
) -> real
    decreases k_end,
{
    if k_end == 0 {
        0real
    } else {
        let kk = (k_end - 1) as int;
        let a = Storage::Bf16.decode(old_bits(inp, lhs_buf, batch.push(row).push(kk)));
        let b = Storage::Bf16.decode(old_bits(inp, rhs_buf, batch.push(col).push(kk)));
        contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, (k_end - 1) as nat) + a * b
    }
}

/// Exact ideal `Cut` partial sum matching `quantity::sum_cuts`.
pub open spec fn contraction_exact_cut(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    batch: Shape,
    row: int,
    col: int,
    k_end: nat,
) -> Cut
    decreases k_end,
{
    if k_end == 0 {
        Cut::point(0real)
    } else {
        let kk = (k_end - 1) as int;
        let a = Storage::Bf16.decode(old_bits(inp, lhs_buf, batch.push(row).push(kk)));
        let b = Storage::Bf16.decode(old_bits(inp, rhs_buf, batch.push(col).push(kk)));
        contraction_exact_cut(inp, lhs_buf, rhs_buf, batch, row, col, (k_end - 1) as nat).add(
            Cut::point(a).mul(Cut::point(b)),
        )
    }
}

pub proof fn lemma_contraction_cut_is_point(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    batch: Shape,
    row: int,
    col: int,
    k_end: nat,
)
    ensures
        contraction_exact_cut(inp, lhs_buf, rhs_buf, batch, row, col, k_end) == Cut::point(
            contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_end),
        ),
    decreases k_end,
{
    if k_end > 0 {
        let prev = (k_end - 1) as nat;
        lemma_contraction_cut_is_point(inp, lhs_buf, rhs_buf, batch, row, col, prev);
        let kk = prev as int;
        let a = Storage::Bf16.decode(old_bits(inp, lhs_buf, batch.push(row).push(kk)));
        let b = Storage::Bf16.decode(old_bits(inp, rhs_buf, batch.push(col).push(kk)));
        ring::lemma_mul_points(a, b);
        addition::lemma_add_points(
            contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, prev),
            a * b,
        );
    }
}

/// Left-associated row-major Horner flat index of `cs` within shape `sh`.
pub open spec fn horner_flat(sh: Shape, cs: Shape) -> int
    decreases sh.len(),
{
    if sh.len() == 0 {
        0
    } else if sh.len() == 1 {
        cs[0]
    } else {
        horner_flat(sh.drop_last(), cs.drop_last()) * sh.last() + cs.last()
    }
}

pub proof fn lemma_size_drop_last(sh: Shape)
    requires
        sh.len() >= 1,
        positive(sh),
    ensures
        positive(sh.drop_last()),
        size(sh) == size(sh.drop_last()) * (sh.last() as nat),
    decreases sh.len(),
{
    if sh.len() == 1 {
        assert(sh.skip(1) =~= Seq::<int>::empty());
        assert(sh.drop_last() =~= Seq::<int>::empty());
        assert(size(sh.drop_last()) == 1nat && sh.last() == sh[0]);
        assert(size(sh) == (sh[0] as nat) * 1nat);
        assert((sh[0] as nat) * 1nat == 1nat * (sh[0] as nat)) by (nonlinear_arith);
    } else {
        let tail = sh.skip(1);
        assert(positive(tail));
        lemma_size_drop_last(tail);
        assert(tail.drop_last() =~= sh.drop_last().skip(1));
        assert(tail.last() == sh.last());
        assert(sh.drop_last()[0] == sh[0]);
        assert(size(sh) == (sh[0] as nat) * size(tail));
        assert(size(sh.drop_last()) == (sh[0] as nat) * size(sh.drop_last().skip(1)));
        assert((sh[0] as nat) * (size(tail.drop_last()) * (sh.last() as nat)) == ((sh[0] as nat)
            * size(tail.drop_last())) * (sh.last() as nat)) by (nonlinear_arith);
    }
}

pub proof fn lemma_size_positive(sh: Shape)
    requires
        positive(sh),
    ensures
        size(sh) > 0,
    decreases sh.len(),
{
    if sh.len() > 0 {
        assert(positive(sh.skip(1)));
        lemma_size_positive(sh.skip(1));
        assert((sh[0] as nat) * size(sh.skip(1)) > 0) by (nonlinear_arith)
            requires
                sh[0] > 0,
                size(sh.skip(1)) > 0,
        ;
    }
}

pub proof fn lemma_coord_drop_last(sh: Shape, idx: int)
    requires
        sh.len() >= 1,
        positive(sh),
        0 <= idx < size(sh) as int,
    ensures
        coord(sh, idx).last() == idx % sh.last(),
        coord(sh, idx).drop_last() =~= coord(sh.drop_last(), idx / sh.last()),
{
    let n = sh.len() as int;
    assert(sh.skip(n) =~= Seq::<int>::empty());
    assert(size(sh.skip(n)) == 1nat);
    assert(coord(sh, idx).last() == (idx / 1int) % sh.last());
    assert forall|j: int| 0 <= j < n - 1 implies coord(sh, idx).drop_last()[j] == coord(
        sh.drop_last(),
        idx / sh.last(),
    )[j] by {
        let s_suf = sh.skip(j + 1);
        assert(s_suf.len() >= 1 && positive(s_suf));
        lemma_size_drop_last(s_suf);
        let d_suf = sh.drop_last().skip(j + 1);
        assert(s_suf.drop_last() =~= d_suf);
        assert(s_suf.last() == sh.last());
        lemma_size_positive(d_suf);
        lemma_div_denominator(idx, sh.last(), size(d_suf) as int);
        assert((size(d_suf) as int) * sh.last() == sh.last() * (size(d_suf) as int))
            by (nonlinear_arith);
    }
}

/// Arbitrary-rank Horner bijection: `0 <= horner_flat(sh, cs) < size(sh)` and
/// `coord(sh, horner_flat(sh, cs)) =~= cs` for any `sh.len() >= 1`.
pub proof fn lemma_horner_coord(sh: Shape, cs: Shape)
    requires
        sh.len() >= 1,
        sh.len() == cs.len(),
        inside(sh, cs),
    ensures
        0 <= horner_flat(sh, cs) < size(sh) as int,
        coord(sh, horner_flat(sh, cs)) =~= cs,
    decreases sh.len(),
{
    assert(positive(sh)) by {
        assert forall|j: int| 0 <= j < sh.len() implies sh[j] > 0 by {
            assert(0 <= cs[j] < sh[j]);
        }
    }
    if sh.len() == 1 {
        assert(sh.skip(1) =~= Seq::<int>::empty());
        assert(size(sh) == (sh[0] as nat) * 1nat);
        lemma_small_mod(cs[0] as nat, sh[0] as nat);
        assert(coord(sh, cs[0]).len() == 1 && coord(sh, cs[0])[0] == cs[0]);
    } else {
        let sh0 = sh.drop_last();
        let cs0 = cs.drop_last();
        assert(inside(sh0, cs0));
        lemma_horner_coord(sh0, cs0);
        lemma_size_drop_last(sh);
        let q = horner_flat(sh0, cs0);
        let r = cs.last();
        let d = sh.last();
        let idx = q * d + r;
        assert(0 <= idx && idx < (size(sh0) as int) * d) by (nonlinear_arith)
            requires
                0 <= q < size(sh0) as int,
                0 <= r < d,
                idx == q * d + r,
        ;
        lemma_fundamental_div_mod_converse(idx, d, q, r);
        lemma_coord_drop_last(sh, idx);
        assert forall|j: int| 0 <= j < cs.len() implies #[trigger] coord(sh, idx)[j] == cs[j] by {
            if j == cs.len() - 1 {
                assert(coord(sh, idx).last() == r);
            } else {
                assert(coord(sh, idx).drop_last()[j] == cs0[j]);
            }
        }
        assert(coord(sh, idx) =~= cs);
    }
}

/// Pure spec predicate for matching a dimension expression against `DimSource`.
pub open spec fn dim_expr_matches(nodes: Seq<Expr>, id: ValueId, d: DimSource) -> bool {
    match node_at(nodes, id) {
        Some(Expr::Dim { id: did }) => d == (DimSource::Sym {
            dim_id: did,
            min: d.min_val(),
            max: d.max_val(),
            multiple_of: d.multiple(),
        }),
        Some(Expr::IntLit { int_val }) => int_val > 0 && int_val <= u64::MAX && d
            == DimSource::Const(int_val as u64),
        _ => false,
    }
}

/// Pure spec predicate for a rank-`len` (`len >= 1`) Horner coordinate prefix AST.
pub open spec fn horner_prefix_matches(
    nodes: Seq<Expr>,
    id: ValueId,
    dims: Seq<DimSource>,
    axes: Seq<u32>,
    len: nat,
) -> bool
    decreases len,
{
    &&& 1 <= len <= dims.len() && len <= axes.len()
    &&& if len == 1 {
        node_at(nodes, id) == Some(Expr::Coord { axis: axes[0] })
    } else {
        match node_at(nodes, id) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                &&& node_at(nodes, rhs) == Some(Expr::Coord { axis: axes[(len - 1) as int] })
                &&& match node_at(nodes, lhs) {
                    Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: prev, rhs: dim_id }) => {
                        &&& dim_expr_matches(nodes, dim_id, dims[(len - 1) as int])
                        &&& horner_prefix_matches(nodes, prev, dims, axes, (len - 1) as nat)
                    },
                    _ => false,
                }
            },
            _ => false,
        }
    }
}

/// Pure spec predicate for an arbitrary-rank row-major `Read` over `[dims.., k_dim]`.
pub open spec fn contraction_read_matches(
    nodes: Seq<Expr>,
    id: ValueId,
    buf: u32,
    dims: Seq<DimSource>,
    axes: Seq<u32>,
    k_dim: DimSource,
) -> bool {
    &&& dims.len() >= 1 && axes.len() == dims.len()
    &&& match node_at(nodes, id) {
        Some(Expr::Read { buf: b, index }) => b == buf && match node_at(nodes, index) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                &&& node_at(nodes, rhs) == Some(Expr::Local { depth: 0 })
                &&& match node_at(nodes, lhs) {
                    Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: pref, rhs: kid }) => {
                        &&& horner_prefix_matches(nodes, pref, dims, axes, dims.len())
                        &&& (dim_expr_matches(nodes, kid, k_dim) || node_at(nodes, kid) == Some(
                            Expr::Length { buf, axis: dims.len() as u32 },
                        ))
                    },
                    _ => false,
                }
            },
            _ => false,
        },
        _ => false,
    }
}

pub proof fn lemma_dim_expr_eval(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    rank: int,
    id: ValueId,
    d: DimSource,
)
    requires
        d.valid_in(s.domain.dims@),
        dim_expr_matches(s.math.nodes@, id, d),
    ensures
        expr_sort(s, rank, lsorts, &id) == Some(Sort::Int),
        eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(d.eval(inp)),
{
}

pub proof fn lemma_horner_prefix_eval(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    dims: Seq<DimSource>,
    axes: Seq<u32>,
    len: nat,
    id: ValueId,
)
    requires
        1 <= len <= dims.len() && len <= axes.len(),
        horner_prefix_matches(s.math.nodes@, id, dims, axes, len),
        forall|j: int| 0 <= j < len ==> (#[trigger] dims[j]).valid_in(s.domain.dims@),
        forall|j: int| 0 <= j < len ==> (#[trigger] axes[j]) < coords.len(),
    ensures
        expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Int),
        ({
            let sh = Seq::new(len, |j: int| dims[j].eval(inp));
            let cs = Seq::new(len, |j: int| coords[axes[j] as int]);
            eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(horner_flat(sh, cs))
        }),
    decreases len,
{
    let sh = Seq::new(len, |j: int| dims[j].eval(inp));
    let cs = Seq::new(len, |j: int| coords[axes[j] as int]);
    if len == 1 {
        assert(horner_flat(sh, cs) == cs[0]);
    } else {
        match node_at(s.math.nodes@, id) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => match node_at(
                s.math.nodes@,
                lhs,
            ) {
                Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: prev, rhs: dim_id }) => {
                    lemma_horner_prefix_eval(
                        s,
                        inp,
                        coords,
                        locals,
                        lsorts,
                        dims,
                        axes,
                        (len - 1) as nat,
                        prev,
                    );
                    lemma_dim_expr_eval(
                        s,
                        inp,
                        coords,
                        locals,
                        lsorts,
                        coords.len() as int,
                        dim_id,
                        dims[(len - 1) as int],
                    );
                    assert(sh.drop_last() =~= Seq::new(
                        (len - 1) as nat,
                        |j: int| dims[j].eval(inp),
                    ));
                    assert(cs.drop_last() =~= Seq::new(
                        (len - 1) as nat,
                        |j: int| coords[axes[j] as int],
                    ));
                    assert(expr_sort(s, coords.len() as int, lsorts, &rhs) == Some(Sort::Int));
                    assert(expr_sort(s, coords.len() as int, lsorts, &lhs) == Some(Sort::Int));
                    assert(expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Int));
                    assert(eval_node(s, s.math.nodes@, inp, coords, locals, &rhs) == Value::Int(
                        cs.last(),
                    ));
                    assert(eval_node(s, s.math.nodes@, inp, coords, locals, &lhs) == Value::Int(
                        horner_flat(sh.drop_last(), cs.drop_last()) * sh.last(),
                    ));
                },
                _ => {},
            },
            _ => {},
        }
    }
}

pub proof fn lemma_contraction_read_eval(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    k_idx: int,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    buf: u32,
    dims: Seq<DimSource>,
    axes: Seq<u32>,
    k_dim: DimSource,
    id: ValueId,
)
    requires
        graph_ordered(s.math.nodes@),
        buf < s.domain.buffers@.len(),
        readable_buffer(s, buf as int),
        s.domain.buffers@[buf as int].dtype == Storage::Bf16,
        dims.len() >= 1 && dims.len() < u32::MAX && axes.len() == dims.len(),
        s.domain.buffers@[buf as int].shape@.len() == dims.len() + 1,
        buffer_shape(s, inp, buf as int) == eval_dims(dims, inp).push(k_dim.eval(inp)),
        buffer_input_ok(s, inp, buf as int),
        k_dim.valid_in(s.domain.dims@),
        forall|j: int| 0 <= j < dims.len() ==> (#[trigger] dims[j]).valid_in(s.domain.dims@),
        forall|j: int| 0 <= j < axes.len() ==> (#[trigger] axes[j]) < coords.len(),
        forall|j: int|
            0 <= j < dims.len() ==> 0 <= coords[(#[trigger] axes[j]) as int] < dims[j].eval(inp),
        0 <= k_idx < k_dim.eval(inp),
        locals.len() >= 1 && locals[0] == Value::Int(k_idx),
        lsorts.len() >= 1 && lsorts[0] == Sort::Int,
        contraction_read_matches(s.math.nodes@, id, buf, dims, axes, k_dim),
    ensures
        expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Real),
        ({
            let cs = Seq::new(dims.len(), |j: int| coords[axes[j] as int]).push(k_idx);
            let bits = old_bits(inp, buf as int, cs);
            eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Real(
                exact(Storage::Bf16.decode(bits)),
            )
        }),
{
    match node_at(s.math.nodes@, id) {
        Some(Expr::Read { buf: b, index }) => match node_at(s.math.nodes@, index) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => match node_at(
                s.math.nodes@,
                lhs,
            ) {
                Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: pref, rhs: kid }) => {
                    lemma_horner_prefix_eval(
                        s,
                        inp,
                        coords,
                        locals,
                        lsorts,
                        dims,
                        axes,
                        dims.len(),
                        pref,
                    );
                    let k_val = k_dim.eval(inp);
                    let sh0 = eval_dims(dims, inp);
                    let sh = sh0.push(k_val);
                    let cs0 = Seq::new(dims.len(), |j: int| coords[axes[j] as int]);
                    let cs = cs0.push(k_idx);
                    assert(sh.drop_last() =~= sh0 && cs.drop_last() =~= cs0);
                    assert(inside(sh, cs));
                    if dim_expr_matches(s.math.nodes@, kid, k_dim) {
                        lemma_dim_expr_eval(
                            s,
                            inp,
                            coords,
                            locals,
                            lsorts,
                            coords.len() as int,
                            kid,
                            k_dim,
                        );
                    } else {
                        assert(node_at(s.math.nodes@, kid) == Some(
                            Expr::Length { buf, axis: dims.len() as u32 },
                        ));
                        assert(expr_sort(s, coords.len() as int, lsorts, &kid) == Some(Sort::Int));
                        assert(buffer_shape(s, inp, buf as int)[dims.len() as int] == k_val);
                        assert(extent(
                            s.domain.buffers@[buf as int].shape@[dims.len() as int],
                            inp.dims,
                        ) == k_val);
                        assert(eval_node(s, s.math.nodes@, inp, coords, locals, &kid) == Value::Int(
                            k_val,
                        ));
                    }
                    assert(expr_sort(s, coords.len() as int, lsorts, &rhs) == Some(Sort::Int));
                    assert(expr_sort(s, coords.len() as int, lsorts, &lhs) == Some(Sort::Int));
                    assert(expr_sort(s, coords.len() as int, lsorts, &index) == Some(Sort::Int));
                    assert(expr_sort(s, coords.len() as int, lsorts, &id) == Some(Sort::Real));

                    let idx = horner_flat(sh, cs);
                    assert(eval_node(s, s.math.nodes@, inp, coords, locals, &rhs) == Value::Int(
                        k_idx,
                    ));
                    assert(eval_node(s, s.math.nodes@, inp, coords, locals, &lhs) == Value::Int(
                        horner_flat(sh0, cs0) * k_val,
                    ));
                    assert(eval_node(s, s.math.nodes@, inp, coords, locals, &index) == Value::Int(
                        idx,
                    ));
                    lemma_horner_coord(sh, cs);
                    let tensor = (inp.tensors)(b);
                    assert(tensor.defined && tensor.dims == sh && inside(sh, cs));
                    assert(Storage::Bf16.finite(tensor.get(cs)));
                },
                _ => {},
            },
            _ => {},
        },
        _ => {},
    }
}

proof fn lemma_fold_step_once(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    lhs_buf: u32,
    rhs_buf: u32,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    k_dim: DimSource,
    step: ValueId,
    a_read: ValueId,
    b_read: ValueId,
    i: int,
    acc_mag: real,
) -> (next_mag: real)
    requires
        graph_ordered(s.math.nodes@),
        lhs_buf < s.domain.buffers@.len() && rhs_buf < s.domain.buffers@.len(),
        readable_buffer(s, lhs_buf as int) && readable_buffer(s, rhs_buf as int),
        s.domain.buffers@[lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[rhs_buf as int].dtype == Storage::Bf16,
        coords.len() >= 2 && coords.len() < u32::MAX,
        lhs_dims.len() == coords.len() - 1 && rhs_dims.len() == coords.len() - 1,
        lhs_axes.len() == coords.len() - 1 && rhs_axes.len() == coords.len() - 1,
        forall|j: int| 0 <= j < coords.len() - 2 ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < coords.len() - 2 ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[coords.len() - 2] == (coords.len() - 2) as u32,
        rhs_axes[coords.len() - 2] == (coords.len() - 1) as u32,
        s.domain.buffers@[lhs_buf as int].shape@.len() == coords.len(),
        s.domain.buffers@[rhs_buf as int].shape@.len() == coords.len(),
        buffer_shape(s, inp, lhs_buf as int) == eval_dims(lhs_dims, inp).push(k_dim.eval(inp)),
        buffer_shape(s, inp, rhs_buf as int) == eval_dims(rhs_dims, inp).push(k_dim.eval(inp)),
        buffer_input_ok(s, inp, lhs_buf as int) && buffer_input_ok(s, inp, rhs_buf as int),
        k_dim.valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < lhs_dims.len() ==> (#[trigger] lhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> (#[trigger] rhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < lhs_dims.len() ==> 0 <= coords[(#[trigger] lhs_axes[j]) as int]
                < lhs_dims[j].eval(inp),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> 0 <= coords[(#[trigger] rhs_axes[j]) as int]
                < rhs_dims[j].eval(inp),
        0 <= i < k_dim.eval(inp),
        abs(
            contraction_exact_real(
                inp,
                lhs_buf as int,
                rhs_buf as int,
                coords.subrange(0, coords.len() - 2),
                coords[coords.len() - 2],
                coords[coords.len() - 1],
                i as nat,
            ),
        ) <= acc_mag,
        match node_at(s.math.nodes@, step) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                &&& node_at(s.math.nodes@, lhs) == Some(Expr::Local { depth: 1 })
                &&& node_at(s.math.nodes@, rhs) == Some(
                    Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                )
            },
            _ => false,
        },
        contraction_read_matches(s.math.nodes@, a_read, lhs_buf, lhs_dims, lhs_axes, k_dim),
        contraction_read_matches(s.math.nodes@, b_read, rhs_buf, rhs_dims, rhs_axes, k_dim),
    ensures
        abs(
            contraction_exact_real(
                inp,
                lhs_buf as int,
                rhs_buf as int,
                coords.subrange(0, coords.len() - 2),
                coords[coords.len() - 2],
                coords[coords.len() - 1],
                (i + 1) as nat,
            ),
        ) <= next_mag,
        next_mag >= 0real,
        ({
            let batch = coords.subrange(0, coords.len() - 2);
            let row = coords[coords.len() - 2];
            let col = coords[coords.len() - 1];
            let acc = Value::Real(
                Number {
                    x: contraction_exact_real(
                        inp,
                        lhs_buf as int,
                        rhs_buf as int,
                        batch,
                        row,
                        col,
                        i as nat,
                    ),
                    mag: acc_mag,
                    valid: true,
                },
            );
            eval_node(s, s.math.nodes@, inp, coords, seq![Value::Int(i), acc], &step)
                == Value::Real(
                Number {
                    x: contraction_exact_real(
                        inp,
                        lhs_buf as int,
                        rhs_buf as int,
                        batch,
                        row,
                        col,
                        (i + 1) as nat,
                    ),
                    mag: next_mag,
                    valid: true,
                },
            )
        }),
{
    let r = coords.len() - 2;
    let batch = coords.subrange(0, r);
    let row = coords[r];
    let col = coords[r + 1];
    let acc_num = Number {
        x: contraction_exact_real(inp, lhs_buf as int, rhs_buf as int, batch, row, col, i as nat),
        mag: acc_mag,
        valid: true,
    };
    let acc = Value::Real(acc_num);
    let frame = seq![Value::Int(i), acc];
    let lsorts = seq![Sort::Int, Sort::Real];
    lemma_contraction_read_eval(
        s,
        inp,
        coords,
        i,
        frame,
        lsorts,
        lhs_buf,
        lhs_dims,
        lhs_axes,
        k_dim,
        a_read,
    );
    lemma_contraction_read_eval(
        s,
        inp,
        coords,
        i,
        frame,
        lsorts,
        rhs_buf,
        rhs_dims,
        rhs_axes,
        k_dim,
        b_read,
    );
    assert(Seq::new(lhs_dims.len(), |j: int| coords[lhs_axes[j] as int]).push(i) =~= batch.push(
        row,
    ).push(i));
    assert(Seq::new(rhs_dims.len(), |j: int| coords[rhs_axes[j] as int]).push(i) =~= batch.push(
        col,
    ).push(i));
    let a_val = Storage::Bf16.decode(old_bits(inp, lhs_buf as int, batch.push(row).push(i)));
    let b_val = Storage::Bf16.decode(old_bits(inp, rhs_buf as int, batch.push(col).push(i)));
    let prod = exact(a_val).times(exact(b_val));
    assert(abs(a_val * b_val) == abs(a_val) * abs(b_val)) by {
        let aa = if a_val >= 0real {
            a_val
        } else {
            -a_val
        };
        let bb = if b_val >= 0real {
            b_val
        } else {
            -b_val
        };
        if a_val >= 0real && b_val >= 0real {
            assert(a_val * b_val >= 0real && a_val * b_val == aa * bb) by (nonlinear_arith)
                requires
                    a_val >= 0real && b_val >= 0real && aa == a_val && bb == b_val,
            ;
        } else if a_val >= 0real && b_val < 0real {
            assert(a_val * b_val <= 0real && -(a_val * b_val) == aa * bb) by (nonlinear_arith)
                requires
                    a_val >= 0real && b_val < 0real && aa == a_val && bb == -b_val,
            ;
        } else if a_val < 0real && b_val >= 0real {
            assert(a_val * b_val <= 0real && -(a_val * b_val) == aa * bb) by (nonlinear_arith)
                requires
                    a_val < 0real && b_val >= 0real && aa == -a_val && bb == b_val,
            ;
        } else {
            assert(a_val * b_val >= 0real && a_val * b_val == aa * bb) by (nonlinear_arith)
                requires
                    a_val < 0real && b_val < 0real && aa == -a_val && bb == -b_val,
            ;
        }
    }
    let next_num = acc_num.plus(prod);
    assert(abs(next_num.x) <= next_num.mag);
    match node_at(s.math.nodes@, step) {
        Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
            assert(eval_node(s, s.math.nodes@, inp, coords, frame, &lhs) == acc);
            assert(eval_node(s, s.math.nodes@, inp, coords, frame, &rhs) == Value::Real(prod));
            assert(eval_node(s, s.math.nodes@, inp, coords, frame, &step) == Value::Real(next_num));
        },
        _ => {},
    }
    next_num.mag
}

/// Inductive evaluation of `Expr::Fold` (Add-accumulation of BF16 products) over `i..k`.
pub proof fn lemma_contraction_fold_eval(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    lhs_buf: u32,
    rhs_buf: u32,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    k_dim: DimSource,
    step: ValueId,
    a_read: ValueId,
    b_read: ValueId,
    i: int,
    acc_mag: real,
)
    requires
        graph_ordered(s.math.nodes@),
        lhs_buf < s.domain.buffers@.len() && rhs_buf < s.domain.buffers@.len(),
        readable_buffer(s, lhs_buf as int) && readable_buffer(s, rhs_buf as int),
        s.domain.buffers@[lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[rhs_buf as int].dtype == Storage::Bf16,
        coords.len() >= 2 && coords.len() < u32::MAX,
        lhs_dims.len() == coords.len() - 1 && rhs_dims.len() == coords.len() - 1,
        lhs_axes.len() == coords.len() - 1 && rhs_axes.len() == coords.len() - 1,
        forall|j: int| 0 <= j < coords.len() - 2 ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < coords.len() - 2 ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[coords.len() - 2] == (coords.len() - 2) as u32,
        rhs_axes[coords.len() - 2] == (coords.len() - 1) as u32,
        s.domain.buffers@[lhs_buf as int].shape@.len() == coords.len(),
        s.domain.buffers@[rhs_buf as int].shape@.len() == coords.len(),
        buffer_shape(s, inp, lhs_buf as int) == eval_dims(lhs_dims, inp).push(k_dim.eval(inp)),
        buffer_shape(s, inp, rhs_buf as int) == eval_dims(rhs_dims, inp).push(k_dim.eval(inp)),
        buffer_input_ok(s, inp, lhs_buf as int) && buffer_input_ok(s, inp, rhs_buf as int),
        k_dim.valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < lhs_dims.len() ==> (#[trigger] lhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> (#[trigger] rhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < lhs_dims.len() ==> 0 <= coords[(#[trigger] lhs_axes[j]) as int]
                < lhs_dims[j].eval(inp),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> 0 <= coords[(#[trigger] rhs_axes[j]) as int]
                < rhs_dims[j].eval(inp),
        0 <= i <= k_dim.eval(inp),
        abs(
            contraction_exact_real(
                inp,
                lhs_buf as int,
                rhs_buf as int,
                coords.subrange(0, coords.len() - 2),
                coords[coords.len() - 2],
                coords[coords.len() - 1],
                i as nat,
            ),
        ) <= acc_mag,
        match node_at(s.math.nodes@, step) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                &&& node_at(s.math.nodes@, lhs) == Some(Expr::Local { depth: 1 })
                &&& node_at(s.math.nodes@, rhs) == Some(
                    Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                )
            },
            _ => false,
        },
        contraction_read_matches(s.math.nodes@, a_read, lhs_buf, lhs_dims, lhs_axes, k_dim),
        contraction_read_matches(s.math.nodes@, b_read, rhs_buf, rhs_dims, rhs_axes, k_dim),
    ensures
        ({
            let batch = coords.subrange(0, coords.len() - 2);
            let row = coords[coords.len() - 2];
            let col = coords[coords.len() - 1];
            let k = k_dim.eval(inp);
            let ev = eval_steps(
                s,
                s.math.nodes@,
                inp,
                coords,
                Seq::empty(),
                None,
                step,
                i,
                k,
                Value::Real(
                    Number {
                        x: contraction_exact_real(
                            inp,
                            lhs_buf as int,
                            rhs_buf as int,
                            batch,
                            row,
                            col,
                            i as nat,
                        ),
                        mag: acc_mag,
                        valid: true,
                    },
                ),
            );
            ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && abs(ev->Real_0.x)
                <= ev->Real_0.mag && ev->Real_0.x == contraction_exact_real(
                inp,
                lhs_buf as int,
                rhs_buf as int,
                batch,
                row,
                col,
                k as nat,
            )
        }),
    decreases k_dim.eval(inp) - i,
{
    hide(buffer_input_ok);
    reveal_with_fuel(eval_steps, 2);
    let k = k_dim.eval(inp);
    let batch = coords.subrange(0, coords.len() - 2);
    let row = coords[coords.len() - 2];
    let col = coords[coords.len() - 1];
    let acc_num = Number {
        x: contraction_exact_real(inp, lhs_buf as int, rhs_buf as int, batch, row, col, i as nat),
        mag: acc_mag,
        valid: true,
    };
    let acc = Value::Real(acc_num);
    if i < k {
        let frame = seq![Value::Int(i), acc];
        assert(frame + Seq::<Value>::empty() =~= frame);
        let next_mag = lemma_fold_step_once(
            s,
            inp,
            coords,
            lhs_buf,
            rhs_buf,
            lhs_dims,
            rhs_dims,
            lhs_axes,
            rhs_axes,
            k_dim,
            step,
            a_read,
            b_read,
            i,
            acc_mag,
        );
        let term = Value::Real(
            Number {
                x: contraction_exact_real(
                    inp,
                    lhs_buf as int,
                    rhs_buf as int,
                    batch,
                    row,
                    col,
                    (i + 1) as nat,
                ),
                mag: next_mag,
                valid: true,
            },
        );
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &step) == term);
        assert(value_valid(term));
        assert(eval_steps(s, s.math.nodes@, inp, coords, Seq::empty(), None, step, i, k, acc)
            == eval_steps(s, s.math.nodes@, inp, coords, Seq::empty(), None, step, i + 1, k, term));
        lemma_contraction_fold_eval(
            s,
            inp,
            coords,
            lhs_buf,
            rhs_buf,
            lhs_dims,
            rhs_dims,
            lhs_axes,
            rhs_axes,
            k_dim,
            step,
            a_read,
            b_read,
            i + 1,
            next_mag,
        );
    }
}

/// Inductive evaluation of `Expr::Reduce { kind: ReduceKind::Sum, .. }` over `i..k`.
pub proof fn lemma_contraction_reduce_eval(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    lhs_buf: u32,
    rhs_buf: u32,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    k_dim: DimSource,
    body: ValueId,
    a_read: ValueId,
    b_read: ValueId,
    i: int,
    acc_mag: real,
)
    requires
        graph_ordered(s.math.nodes@),
        lhs_buf < s.domain.buffers@.len() && rhs_buf < s.domain.buffers@.len(),
        readable_buffer(s, lhs_buf as int) && readable_buffer(s, rhs_buf as int),
        s.domain.buffers@[lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[rhs_buf as int].dtype == Storage::Bf16,
        coords.len() >= 2 && coords.len() < u32::MAX,
        lhs_dims.len() == coords.len() - 1 && rhs_dims.len() == coords.len() - 1,
        lhs_axes.len() == coords.len() - 1 && rhs_axes.len() == coords.len() - 1,
        forall|j: int| 0 <= j < coords.len() - 2 ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < coords.len() - 2 ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[coords.len() - 2] == (coords.len() - 2) as u32,
        rhs_axes[coords.len() - 2] == (coords.len() - 1) as u32,
        s.domain.buffers@[lhs_buf as int].shape@.len() == coords.len(),
        s.domain.buffers@[rhs_buf as int].shape@.len() == coords.len(),
        buffer_shape(s, inp, lhs_buf as int) == eval_dims(lhs_dims, inp).push(k_dim.eval(inp)),
        buffer_shape(s, inp, rhs_buf as int) == eval_dims(rhs_dims, inp).push(k_dim.eval(inp)),
        buffer_input_ok(s, inp, lhs_buf as int) && buffer_input_ok(s, inp, rhs_buf as int),
        k_dim.valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < lhs_dims.len() ==> (#[trigger] lhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> (#[trigger] rhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < lhs_dims.len() ==> 0 <= coords[(#[trigger] lhs_axes[j]) as int]
                < lhs_dims[j].eval(inp),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> 0 <= coords[(#[trigger] rhs_axes[j]) as int]
                < rhs_dims[j].eval(inp),
        0 <= i <= k_dim.eval(inp),
        abs(
            contraction_exact_real(
                inp,
                lhs_buf as int,
                rhs_buf as int,
                coords.subrange(0, coords.len() - 2),
                coords[coords.len() - 2],
                coords[coords.len() - 1],
                i as nat,
            ),
        ) <= acc_mag,
        node_at(s.math.nodes@, body) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
        ),
        contraction_read_matches(s.math.nodes@, a_read, lhs_buf, lhs_dims, lhs_axes, k_dim),
        contraction_read_matches(s.math.nodes@, b_read, rhs_buf, rhs_dims, rhs_axes, k_dim),
    ensures
        ({
            let batch = coords.subrange(0, coords.len() - 2);
            let row = coords[coords.len() - 2];
            let col = coords[coords.len() - 1];
            let k = k_dim.eval(inp);
            let ev = eval_steps(
                s,
                s.math.nodes@,
                inp,
                coords,
                Seq::empty(),
                Some(ReduceKind::Sum),
                body,
                i,
                k,
                Value::Real(
                    Number {
                        x: contraction_exact_real(
                            inp,
                            lhs_buf as int,
                            rhs_buf as int,
                            batch,
                            row,
                            col,
                            i as nat,
                        ),
                        mag: acc_mag,
                        valid: true,
                    },
                ),
            );
            ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && abs(ev->Real_0.x)
                <= ev->Real_0.mag && ev->Real_0.x == contraction_exact_real(
                inp,
                lhs_buf as int,
                rhs_buf as int,
                batch,
                row,
                col,
                k as nat,
            )
        }),
    decreases k_dim.eval(inp) - i,
{
    let k = k_dim.eval(inp);
    let batch = coords.subrange(0, coords.len() - 2);
    let row = coords[coords.len() - 2];
    let col = coords[coords.len() - 1];
    let acc_num = Number {
        x: contraction_exact_real(inp, lhs_buf as int, rhs_buf as int, batch, row, col, i as nat),
        mag: acc_mag,
        valid: true,
    };
    let acc = Value::Real(acc_num);
    if i < k {
        let frame = seq![Value::Int(i)];
        assert(frame + Seq::<Value>::empty() =~= frame);
        let lsorts = seq![Sort::Int];
        lemma_contraction_read_eval(
            s,
            inp,
            coords,
            i,
            frame,
            lsorts,
            lhs_buf,
            lhs_dims,
            lhs_axes,
            k_dim,
            a_read,
        );
        lemma_contraction_read_eval(
            s,
            inp,
            coords,
            i,
            frame,
            lsorts,
            rhs_buf,
            rhs_dims,
            rhs_axes,
            k_dim,
            b_read,
        );
        assert(Seq::new(lhs_dims.len(), |j: int| coords[lhs_axes[j] as int]).push(i) =~= batch.push(
            row,
        ).push(i));
        assert(Seq::new(rhs_dims.len(), |j: int| coords[rhs_axes[j] as int]).push(i) =~= batch.push(
            col,
        ).push(i));
        let a_val = Storage::Bf16.decode(old_bits(inp, lhs_buf as int, batch.push(row).push(i)));
        let b_val = Storage::Bf16.decode(old_bits(inp, rhs_buf as int, batch.push(col).push(i)));
        let prod = exact(a_val).times(exact(b_val));
        assert(abs(a_val * b_val) == abs(a_val) * abs(b_val)) by {
            let aa = if a_val >= 0real {
                a_val
            } else {
                -a_val
            };
            let bb = if b_val >= 0real {
                b_val
            } else {
                -b_val
            };
            if a_val >= 0real && b_val >= 0real {
                assert(a_val * b_val >= 0real && a_val * b_val == aa * bb) by (nonlinear_arith)
                    requires
                        a_val >= 0real && b_val >= 0real && aa == a_val && bb == b_val,
                ;
            } else if a_val >= 0real && b_val < 0real {
                assert(a_val * b_val <= 0real && -(a_val * b_val) == aa * bb) by (nonlinear_arith)
                    requires
                        a_val >= 0real && b_val < 0real && aa == a_val && bb == -b_val,
                ;
            } else if a_val < 0real && b_val >= 0real {
                assert(a_val * b_val <= 0real && -(a_val * b_val) == aa * bb) by (nonlinear_arith)
                    requires
                        a_val < 0real && b_val >= 0real && aa == -a_val && bb == b_val,
                ;
            } else {
                assert(a_val * b_val >= 0real && a_val * b_val == aa * bb) by (nonlinear_arith)
                    requires
                        a_val < 0real && b_val < 0real && aa == -a_val && bb == -b_val,
                ;
            }
        }
        let next_num = acc_num.plus(prod);
        assert(abs(next_num.x) <= next_num.mag);
        assert(eval_node(s, s.math.nodes@, inp, coords, frame, &body) == Value::Real(prod));
        assert(combine_reduce(ReduceKind::Sum, acc, Value::Real(prod)) == Value::Real(next_num));
        assert(value_valid(Value::Real(prod)) && value_valid(Value::Real(next_num)));
        lemma_contraction_reduce_eval(
            s,
            inp,
            coords,
            lhs_buf,
            rhs_buf,
            lhs_dims,
            rhs_dims,
            lhs_axes,
            rhs_axes,
            k_dim,
            body,
            a_read,
            b_read,
            i + 1,
            next_num.mag,
        );
    }
}

} // verus!
