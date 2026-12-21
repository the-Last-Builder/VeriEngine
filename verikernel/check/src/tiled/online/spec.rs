//! Operator-agnostic online rescaled-monoid `OpSpec` recognizer and `spec_valid`
//! proof supporting BOTH:
//! (a) 1D flattened `[H*S*128]` / `[KV*S*128]` specs with `Expr::At`, and
//! (b) multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]` specs with
//! symbolic or constant `S` (`DimSource`), arbitrary buffer IDs, arbitrary
//! affine head-group ratio `G = H / KV >= 1`, `[-1, 1]` input ranges,
//! `Bf16 | F32` output, bounded tolerance, and `MaskKind::{Causal, Full, SlidingWindow}`.
pub use super::spec_domain::*;
use super::spec_flat::*;
use super::spec_flat_eval::*;
use super::spec_md::*;
use super::spec_md_eval::*;
pub use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::policy::valid_policies;
use verimath_check::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted as expr_w;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Extent, Mode, OpSpec, Storage, TolerancePolicy, ValueId};
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn spec_buffers_layout_ok(s: &OpSpec, sp: &OnlineReduceSpec) -> bool {
    let r = sp.batch_dims@.len();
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
    &&& sp.mask.well_formed()
    &&& sp.heads > 0 && sp.kv_heads > 0 && sp.per_group > 0
    &&& sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int)
    &&& sp.seq_dim.valid_in(s.domain.dims@)
    &&& forall|j: int| 0 <= j < r ==> (#[trigger] sp.batch_dims@[j]).valid_in(s.domain.dims@)
    &&& match sp.layout {
        SpecLayout::Flat1D => {
            let seq_val = sp.seq_dim.min_val();
            let q_len_u = ((sp.heads as int) * (seq_val as int) * 128) as u64;
            let kv_len_u = ((sp.kv_heads as int) * (seq_val as int) * 128) as u64;
            &&& r == 0 && sp.seq_dim == DimSource::Const(seq_val)
            &&& (sp.heads as int) * (seq_val as int) * 128 <= u64::MAX
            &&& s.domain.buffers@[sp.q_buf as int].shape@ == seq![Extent::Const { val: q_len_u }]
            &&& s.domain.buffers@[sp.k_buf as int].shape@ == seq![Extent::Const { val: kv_len_u }]
            &&& s.domain.buffers@[sp.v_buf as int].shape@ == seq![Extent::Const { val: kv_len_u }]
            &&& s.domain.buffers@[sp.out_buf as int].shape@ == seq![Extent::Const { val: q_len_u }]
        },
        SpecLayout::MultiDim => {
            &&& s.domain.buffers@[sp.q_buf as int].shape@.len() == r + 3
            &&& s.domain.buffers@[sp.k_buf as int].shape@.len() == r + 3
            &&& s.domain.buffers@[sp.v_buf as int].shape@.len() == r + 3
            &&& s.domain.buffers@[sp.out_buf as int].shape@.len() == r + 3
            &&& (forall|j: int|
                0 <= j < r ==> (#[trigger] sp.batch_dims@[j]).matches_extent(
                    s.domain.buffers@[sp.q_buf as int].shape@[j],
                ) && sp.batch_dims@[j].matches_extent(s.domain.buffers@[sp.k_buf as int].shape@[j])
                    && sp.batch_dims@[j].matches_extent(
                    s.domain.buffers@[sp.v_buf as int].shape@[j],
                ) && sp.batch_dims@[j].matches_extent(
                    s.domain.buffers@[sp.out_buf as int].shape@[j],
                ))
            &&& s.domain.buffers@[sp.q_buf as int].shape@[r as int] == (Extent::Const {
                val: sp.heads as u64,
            })
            &&& s.domain.buffers@[sp.k_buf as int].shape@[r as int] == (Extent::Const {
                val: sp.kv_heads as u64,
            })
            &&& s.domain.buffers@[sp.v_buf as int].shape@[r as int] == (Extent::Const {
                val: sp.kv_heads as u64,
            })
            &&& s.domain.buffers@[sp.out_buf as int].shape@[r as int] == (Extent::Const {
                val: sp.heads as u64,
            })
            &&& sp.seq_dim.matches_extent(s.domain.buffers@[sp.q_buf as int].shape@[(r + 1) as int])
            &&& sp.seq_dim.matches_extent(s.domain.buffers@[sp.k_buf as int].shape@[(r + 1) as int])
            &&& sp.seq_dim.matches_extent(s.domain.buffers@[sp.v_buf as int].shape@[(r + 1) as int])
            &&& sp.seq_dim.matches_extent(
                s.domain.buffers@[sp.out_buf as int].shape@[(r + 1) as int],
            )
            &&& s.domain.buffers@[sp.q_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
            &&& s.domain.buffers@[sp.k_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
            &&& s.domain.buffers@[sp.v_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
            &&& s.domain.buffers@[sp.out_buf as int].shape@[(r + 2) as int] == (Extent::Const {
                val: 128,
            })
        },
    }
}

impl OnlineReduceSpec {
    /// Complete structural, mathematical, and evaluation equivalence invariant.
    #[verifier::opaque]
    pub open spec fn valid(&self, s: &OpSpec) -> bool {
        let r = self.batch_dims@.len();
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
        &&& spec_buffers_layout_ok(s, self)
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
                let seq_len = self.seq_dim.eval(&inp);
                let bsh = eval_dims(self.batch_dims@, &inp);
                &&& self.seq_dim.min_val() as int <= seq_len <= self.seq_dim.max_val() as int
                &&& seq_len % (self.seq_dim.multiple() as int) == 0
                &&& (forall|j: int|
                    0 <= j < r ==> self.batch_dims@[j].min_val() as int <= (#[trigger] bsh[j])
                        <= self.batch_dims@[j].max_val() as int && bsh[j] % (
                    self.batch_dims@[j].multiple() as int) == 0)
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
                        let (b_flat, head, i, comp) = split_out_coord(self, &inp, p);
                        let xs = row_samples(s, &inp, self, b_flat, head, i, comp);
                        let exact0 = xs.fold(0, seq_len, Cut::point(0real));
                        let y = exact0.numerator.div(exact0.mass);
                        &&& exact0.normalized() == Some(y)
                        &&& y.wf() && y.abs().le(Cut::point(1real))
                        &&& expr_w::denotes(ev, y)
                        &&& reference_value_defined(self.out_dtype, ev)
                    })
            }
    }
}

/// Match an `OpSpec` to either a 1D flattened or multi-dimensional online
/// rescaled-monoid specification and prove `spec_valid(s)` + `weighted::Samples::fold` equivalence.
pub fn match_online_spec(s: &OpSpec) -> (out: Option<OnlineReduceSpec>)
    ensures
        out is Some ==> out->Some_0.valid(s),
{
    if s.domain.buffers.len() < 4 || s.domain.buffers.len() > 64 || !s.domain.constraints.is_empty()
        || s.effects.access.len() != s.domain.buffers.len() || s.effects.null_slot_protected.len()
        != s.domain.buffers.len() || s.numerics.output_tolerance.len() != s.domain.buffers.len()
        || s.math.outputs.len() != 1 {
        return None;
    }
    if s.domain.dims.len() > 64 || s.domain.scalars.len() > 64 {
        return None;
    }
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic) || !valid_policies(s) {
        return None;
    }
    if !check_graph_ordered_exec(&s.math.nodes) {
        return None;
    }
    let out_def = &s.math.outputs[0];
    let out_buf = out_def.target;
    let root = out_def.body;
    if (out_buf as usize) >= s.domain.buffers.len() {
        return None;
    }
    let out_dtype = s.domain.buffers[out_buf as usize].dtype;
    if !matches!(out_dtype, Storage::Bf16 | Storage::F32) {
        return None;
    }
    if !matches!(s.effects.access[out_buf as usize], Access::Out)
        || s.effects.null_slot_protected[out_buf as usize] {
        return None;
    }
    let policy = match s.numerics.output_tolerance[out_buf as usize] {
        Some(p) => p,
        None => match s.numerics.default_tolerance {
            Some(p) => p,
            None => return None,
        },
    };
    let TolerancePolicy::Bounded { abs_tol, rel_tol, scale } = policy else {
        return None;
    };
    if !check_nonneg_dy(abs_tol) || !check_nonneg_dy(rel_tol) {
        return None;
    }
    let mut dim_witnesses: Vec<u64> = Vec::with_capacity(s.domain.dims.len());
    let mut di: usize = 0;
    while di < s.domain.dims.len()
        invariant
            di <= s.domain.dims@.len() <= 64,
            dim_witnesses@.len() == di,
            forall|k: int|
                0 <= k < di ==> {
                    let d = #[trigger] s.domain.dims@[k];
                    let w = dim_witnesses@[k];
                    d.multiple_of > 0 && 0 < d.min && d.min <= w <= d.max <= u32::MAX && (w as int)
                        % (d.multiple_of as int) == 0
                },
        decreases s.domain.dims.len() - di,
    {
        let d = s.domain.dims[di];
        if d.multiple_of == 0 || d.min == 0 || d.min > d.max || d.max > u32::MAX as u64 {
            return None;
        }
        let w = first_multiple(d.min, d.multiple_of)?;
        if w > d.max {
            return None;
        }
        dim_witnesses.push(w);
        di += 1;
    }

    let mut si: usize = 0;
    while si < s.domain.scalars.len()
        invariant
            si <= s.domain.scalars@.len() <= 64,
            forall|k: int|
                0 <= k < si ==> {
                    let sc = #[trigger] s.domain.scalars@[k];
                    &&& sc.dtype == Storage::U32 && sc.value_range is None && !sc.positive
                    &&& match sc.binds_dim {
                        Some(d) => (d as int) < s.domain.dims@.len(),
                        None => true,
                    }
                },
        decreases s.domain.scalars.len() - si,
    {
        let sc = &s.domain.scalars[si];
        if !matches!(sc.dtype, Storage::U32) || sc.value_range.is_some() || sc.positive {
            return None;
        }
        if let Some(d) = sc.binds_dim {
            if (d as usize) >= s.domain.dims.len() {
                return None;
            }
        }
        si += 1;
    }

    let zero = CoreDy { m: 0, e: 0 };
    let mut bi: usize = 0;
    while bi < s.domain.buffers.len()
        invariant
            bi <= s.domain.buffers@.len(),
            zero == (CoreDy { m: 0, e: 0 }),
            s.effects.access@.len() == s.domain.buffers@.len(),
            s.effects.null_slot_protected@.len() == s.domain.buffers@.len(),
            forall|k: int|
                0 <= k < bi ==> {
                    let b = #[trigger] s.domain.buffers@[k];
                    &&& matches!(
                        b.dtype,
                        Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                            | Storage::F16 | Storage::Bf16 | Storage::F32
                    )
                    &&& b.shape@.len() > 0 && b.elem_invariant is None
                    &&& !s.effects.null_slot_protected@[k]
                    &&& (k == out_buf as int || s.effects.access@[k] == Access::In)
                    &&& (k == out_buf as int ==> b.value_range is None)
                    &&& (match b.value_range {
                        Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
                        None => true,
                    })
                    &&& (forall|ax: int|
                        0 <= ax < b.shape@.len() ==> match #[trigger] b.shape@[ax] {
                            Extent::Const { val } => val > 0,
                            Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len(),
                            _ => false,
                        })
                },
        decreases s.domain.buffers.len() - bi,
    {
        let b = &s.domain.buffers[bi];
        if !matches!(
            b.dtype,
            Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                | Storage::F16 | Storage::Bf16 | Storage::F32
        ) {
            return None;
        }
        if b.shape.is_empty() || b.elem_invariant.is_some() || s.effects.null_slot_protected[bi] {
            return None;
        }
        if bi != out_buf as usize {
            if !matches!(s.effects.access[bi], Access::In) {
                return None;
            }
            if let Some(rng) = b.value_range {
                if !dy_le(rng.lo, zero) || !dy_le(zero, rng.hi) {
                    return None;
                }
                proof {
                    lemma_dy_to_rat_wf(rng.lo);
                    lemma_dy_to_rat_wf(rng.hi);
                    lemma_dy_to_rat_wf(zero);
                    lemma_dy_to_rat_def(rng.lo);
                    lemma_dy_to_rat_def(rng.hi);
                    lemma_dy_to_rat_def(zero);
                    lemma_rat_compare(dy_to_rat(rng.lo), dy_to_rat(zero));
                    lemma_rat_compare(dy_to_rat(zero), dy_to_rat(rng.hi));
                    lemma_dy_scale(zero);
                    assert(real_dy(zero) == 0real) by (nonlinear_arith)
                        requires
                            real_dy(zero) == 0real * two(0),
                    ;
                }
            }
        } else if b.value_range.is_some() {
            return None;
        }
        let mut ax: usize = 0;
        while ax < b.shape.len()
            invariant
                ax <= b.shape@.len(),
                forall|a: int|
                    0 <= a < ax ==> match #[trigger] b.shape@[a] {
                        Extent::Const { val } => val > 0,
                        Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len(),
                        _ => false,
                    },
            decreases b.shape.len() - ax,
        {
            match b.shape[ax] {
                Extent::Const { val } => {
                    if val == 0 {
                        return None;
                    }
                },
                Extent::Dim { dim_id } => {
                    if (dim_id as usize) >= s.domain.dims.len() {
                        return None;
                    }
                },
                _ => return None,
            }
            ax += 1;
        }
        bi += 1;
    }

    let out_shape = &s.domain.buffers[out_buf as usize].shape;
    if out_shape.len() == 1 {
        match_online_spec_flat1d(
            s,
            out_buf,
            root,
            out_dtype,
            abs_tol,
            rel_tol,
            scale,
            &dim_witnesses,
        )
    } else if out_shape.len() >= 3 && out_shape.len() <= 62 {
        match_online_spec_multidim(
            s,
            out_buf,
            root,
            out_dtype,
            abs_tol,
            rel_tol,
            scale,
            &dim_witnesses,
        )
    } else {
        None
    }
}

fn match_online_spec_flat1d(
    s: &OpSpec,
    out_buf: u32,
    root: ValueId,
    out_dtype: Storage,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: verimath_model::opspec::ToleranceScale,
    dim_witnesses: &Vec<u64>,
) -> (out: Option<OnlineReduceSpec>)
    requires
        spec_preamble_ok(s, out_buf, root, out_dtype, abs_tol, rel_tol, scale, dim_witnesses@),
        s.domain.buffers@[out_buf as int].shape@.len() == 1,
    ensures
        out is Some ==> out->Some_0.valid(s),
{
    let out_shape = &s.domain.buffers[out_buf as usize].shape;
    let Extent::Const { val: o_len } = out_shape[0] else {
        return None;
    };
    let m = match_flat1d_ast(s, out_buf, root, o_len)?;
    let _ = &m.ast;
    if m.heads > 65536 || m.time > 65536 {
        return None;
    }
    if m.q_buf == out_buf || m.k_buf == out_buf || m.v_buf == out_buf {
        return None;
    }
    if !check_unit_range_zero(s.domain.buffers[m.q_buf as usize].value_range)
        || !check_unit_range_zero(s.domain.buffers[m.k_buf as usize].value_range)
        || !check_unit_range_zero(s.domain.buffers[m.v_buf as usize].value_range) {
        return None;
    }
    let sp = OnlineReduceSpec {
        layout: SpecLayout::Flat1D,
        mask: m.mask,
        q_buf: m.q_buf,
        k_buf: m.k_buf,
        v_buf: m.v_buf,
        out_buf,
        batch_dims: Vec::new(),
        heads: m.heads,
        kv_heads: m.kv_heads,
        per_group: m.per_group,
        seq_dim: DimSource::Const(m.time as u64),
        out_dtype,
        abs_tol,
        rel_tol,
        scale,
        root,
    };
    proof {
        assert(m.kv_heads <= m.heads && (m.heads as int) * (m.time as int) * 128 <= u64::MAX && (
        m.kv_heads as int) * (m.time as int) * 128 <= u64::MAX) by (nonlinear_arith)
            requires
                m.heads > 0 && m.kv_heads > 0 && m.per_group > 0,
                (m.heads as u64) == (m.kv_heads as u64) * (m.per_group as u64),
                m.heads <= 65536 && m.time <= 65536,
        ;
        assert(s.domain.buffers@[out_buf as int].shape@ =~= seq![Extent::Const { val: o_len }]);
        assert(m.ast@.shape(s.math.nodes@, &sp));
        lemma_flat1d_spec_valid(s, &sp, m.ast@, dim_witnesses@);
    }
    Some(sp)
}

proof fn lemma_flat1d_spec_valid(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    ast: Flat1DAst,
    dim_witnesses: Seq<u64>,
)
    requires
        spec_preamble_ok(
            s,
            sp.out_buf,
            sp.root,
            sp.out_dtype,
            sp.abs_tol,
            sp.rel_tol,
            sp.scale,
            dim_witnesses,
        ),
        spec_buffers_layout_ok(s, sp),
        sp.layout is Flat1D,
        sp.heads <= 65536 && sp.seq_dim.min_val() <= 65536,
        ast.shape(s.math.nodes@, sp),
    ensures
        sp.valid(s),
{
    hide(eval_node);
    hide(eval_expr);
    let out_buf = sp.out_buf;
    let root = sp.root;
    let time = sp.seq_dim.min_val() as int;
    assert(sp.kv_heads <= sp.heads && (sp.kv_heads as int) * time * 128 <= u64::MAX)
        by (nonlinear_arith)
        requires
            sp.heads > 0 && sp.kv_heads > 0 && sp.per_group > 0,
            sp.heads as int == (sp.kv_heads as int) * (sp.per_group as int),
            sp.heads <= 65536 && time <= 65536,
    ;
    let w_inp = lemma_witness_input_valid(s, dim_witnesses);
    lemma_flat1d_sort(s, sp, ast);
    assert forall|bid: int| 0 <= bid < s.domain.buffers@.len() && bid != out_buf as int implies (
    #[trigger] s.effects.access@[bid]) == Access::In by {
        let _b = s.domain.buffers@[bid];
    }
    lemma_math_well_formed_single(s, out_buf, root);
    assert(well_formed(s));
    assert(input_domain_nonempty(s)) by {
        assert(domain_assumptions(s, &w_inp) && constraints_hold(s, &w_inp));
    }
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies {
        &&& outputs_defined(s, &inp)
        &&& (forall|p: Shape|
            inside(buffer_shape(s, &inp, out_buf as int), p) ==> {
                let ev = #[trigger] out_expr_eval(s, &inp, p);
                let (b_flat, head, i, comp) = split_out_coord(sp, &inp, p);
                let xs = row_samples(s, &inp, sp, b_flat, head, i, comp);
                let exact0 = xs.fold(0, sp.seq_dim.eval(&inp), Cut::point(0real));
                let y = exact0.numerator.div(exact0.mass);
                &&& exact0.normalized() == Some(y)
                &&& y.wf() && y.abs().le(Cut::point(1real))
                &&& expr_w::denotes(ev, y)
                &&& reference_value_defined(sp.out_dtype, ev)
            })
    } by {
        assert(buffer_shape(s, &inp, sp.q_buf as int) =~= seq![(sp.heads as int) * time * 128]);
        assert(buffer_shape(s, &inp, sp.k_buf as int) =~= seq![(sp.kv_heads as int) * time * 128]);
        assert(buffer_shape(s, &inp, sp.v_buf as int) =~= seq![(sp.kv_heads as int) * time * 128]);
        assert(buffer_shape(s, &inp, out_buf as int) =~= seq![(sp.heads as int) * time * 128]);
        assert forall|idx: int| 0 <= idx < (sp.kv_heads as int) * time * 128 implies {
            let bits = #[trigger] tensor_bits(&inp, sp.v_buf as int, seq![idx]);
            Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
        } by {
            assert(buffer_input_ok(s, &inp, sp.v_buf as int));
            assert(inside(buffer_shape(s, &inp, sp.v_buf as int), seq![idx]));
        }
        assert forall|p: Shape| inside(buffer_shape(s, &inp, out_buf as int), p) implies {
            let ev = #[trigger] out_expr_eval(s, &inp, p);
            let (b_flat, head, i, comp) = split_out_coord(sp, &inp, p);
            let xs = row_samples(s, &inp, sp, b_flat, head, i, comp);
            let exact0 = xs.fold(0, sp.seq_dim.eval(&inp), Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& exact0.normalized() == Some(y)
            &&& y.wf() && y.abs().le(Cut::point(1real))
            &&& expr_w::denotes(ev, y)
            &&& reference_value_defined(sp.out_dtype, ev)
        } by {
            lemma_eval_flat1d(s, &inp, sp, ast, p);
        }
        lemma_outputs_defined_single(s, &inp, out_buf);
    }
    assert(spec_valid(s));
    lemma_mod_self_0(time);
    assert(sp.valid(s)) by {
        reveal(OnlineReduceSpec::valid);
        assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
            let seq_len = sp.seq_dim.eval(&inp);
            &&& sp.seq_dim.min_val() as int <= seq_len <= sp.seq_dim.max_val() as int
            &&& seq_len % (sp.seq_dim.multiple() as int) == 0
            &&& (forall|cs: Shape|
                inside(buffer_shape(s, &inp, sp.q_buf as int), cs) ==> {
                    let bits = #[trigger] tensor_bits(&inp, sp.q_buf as int, cs);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                })
            &&& (forall|cs: Shape|
                inside(buffer_shape(s, &inp, sp.k_buf as int), cs) ==> {
                    let bits = #[trigger] tensor_bits(&inp, sp.k_buf as int, cs);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                })
            &&& (forall|cs: Shape|
                inside(buffer_shape(s, &inp, sp.v_buf as int), cs) ==> {
                    let bits = #[trigger] tensor_bits(&inp, sp.v_buf as int, cs);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                })
        } by {
            assert(buffer_input_ok(s, &inp, sp.q_buf as int));
            assert(buffer_input_ok(s, &inp, sp.k_buf as int));
            assert(buffer_input_ok(s, &inp, sp.v_buf as int));
        }
    }
}

fn match_online_spec_multidim(
    s: &OpSpec,
    out_buf: u32,
    root: ValueId,
    out_dtype: Storage,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: verimath_model::opspec::ToleranceScale,
    dim_witnesses: &Vec<u64>,
) -> (out: Option<OnlineReduceSpec>)
    requires
        spec_preamble_ok(s, out_buf, root, out_dtype, abs_tol, rel_tol, scale, dim_witnesses@),
        3 <= s.domain.buffers@[out_buf as int].shape@.len() <= 62,
    ensures
        out is Some ==> out->Some_0.valid(s),
{
    let out_shape = &s.domain.buffers[out_buf as usize].shape;
    let r = out_shape.len() - 3;
    let mut batch_dims: Vec<DimSource> = Vec::with_capacity(r);
    let mut j: usize = 0;
    while j < r
        invariant
            j <= r,
            (out_buf as int) < s.domain.buffers@.len(),
            out_shape == &s.domain.buffers@[out_buf as int].shape,
            out_shape@.len() == r + 3,
            r < 60,
            batch_dims@.len() == j,
            forall|k: int|
                0 <= k < j ==> (#[trigger] batch_dims@[k]).valid_in(s.domain.dims@)
                    && batch_dims@[k].matches_extent(out_shape@[k]),
        decreases r - j,
    {
        let d = extract_dim(&s.domain.dims, &out_shape[j])?;
        batch_dims.push(d);
        j += 1;
    }
    let Extent::Const { val: heads_u64 } = out_shape[r] else {
        return None;
    };
    if heads_u64 == 0 || heads_u64 > u32::MAX as u64 {
        return None;
    }
    let heads = heads_u64 as u32;
    let seq_dim = extract_dim(&s.domain.dims, &out_shape[r + 1])?;
    let Extent::Const { val: d_val } = out_shape[r + 2] else {
        return None;
    };
    if d_val != 128 {
        return None;
    }
    let m = match_multidim_ast(s, out_buf, root, &batch_dims, heads, seq_dim)?;
    let _ = &m.ast;
    if m.q_buf == out_buf || m.k_buf == out_buf || m.v_buf == out_buf {
        return None;
    }
    if !check_unit_range_zero(s.domain.buffers[m.q_buf as usize].value_range)
        || !check_unit_range_zero(s.domain.buffers[m.k_buf as usize].value_range)
        || !check_unit_range_zero(s.domain.buffers[m.v_buf as usize].value_range) {
        return None;
    }
    let sp = OnlineReduceSpec {
        layout: SpecLayout::MultiDim,
        mask: m.mask,
        q_buf: m.q_buf,
        k_buf: m.k_buf,
        v_buf: m.v_buf,
        out_buf,
        batch_dims,
        heads,
        kv_heads: m.kv_heads,
        per_group: m.per_group,
        seq_dim,
        out_dtype,
        abs_tol,
        rel_tol,
        scale,
        root,
    };
    proof {
        assert(m.ast@.shape(s.math.nodes@, &sp));
        lemma_multidim_spec_valid(s, &sp, m.ast@, dim_witnesses@);
    }
    Some(sp)
}

proof fn lemma_multidim_spec_valid(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    ast: MultiDimAst,
    dim_witnesses: Seq<u64>,
)
    requires
        spec_preamble_ok(
            s,
            sp.out_buf,
            sp.root,
            sp.out_dtype,
            sp.abs_tol,
            sp.rel_tol,
            sp.scale,
            dim_witnesses,
        ),
        spec_buffers_layout_ok(s, sp),
        sp.layout is MultiDim,
        sp.batch_dims@.len() < 60,
        ast.shape(s.math.nodes@, sp),
    ensures
        sp.valid(s),
{
    hide(eval_node);
    hide(eval_expr);
    let out_buf = sp.out_buf;
    let root = sp.root;
    let r = sp.batch_dims@.len();
    let w_inp = lemma_witness_input_valid(s, dim_witnesses);
    let w_sh = buffer_shape(s, &w_inp, out_buf as int);
    let w_p = Seq::new(w_sh.len(), |_k: int| 0int);
    assert(buffer_input_ok(s, &w_inp, sp.q_buf as int));
    assert(buffer_input_ok(s, &w_inp, sp.k_buf as int));
    assert(buffer_input_ok(s, &w_inp, sp.v_buf as int));
    assert(w_sh =~= buffer_shape(s, &w_inp, sp.q_buf as int)) by {
        assert forall|k: int| 0 <= k < w_sh.len() implies w_sh[k] == buffer_shape(
            s,
            &w_inp,
            sp.q_buf as int,
        )[k] by {
            if k < r {
                assert(sp.batch_dims@[k].matches_extent(
                    s.domain.buffers@[out_buf as int].shape@[k],
                ));
                assert(sp.batch_dims@[k].matches_extent(
                    s.domain.buffers@[sp.q_buf as int].shape@[k],
                ));
            }
        }
    }
    assert(positive(w_sh));
    assert(inside(w_sh, w_p));
    assert(sp.seq_dim.eval(&w_inp) > 0) by {
        match sp.seq_dim {
            DimSource::Const(_) => {},
            DimSource::Sym { dim_id, .. } => {
                assert(dim_assignment_ok(s, &w_inp, dim_id as int));
            },
        }
    }
    assert forall|cs: Shape| inside(buffer_shape(s, &w_inp, sp.v_buf as int), cs) implies {
        let bits = #[trigger] tensor_bits(&w_inp, sp.v_buf as int, cs);
        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
    } by {
        assert(buffer_input_ok(s, &w_inp, sp.v_buf as int));
    }
    lemma_eval_multidim(s, &w_inp, sp, ast, w_p);
    assert forall|bid: int| 0 <= bid < s.domain.buffers@.len() && bid != out_buf as int implies (
    #[trigger] s.effects.access@[bid]) == Access::In by {
        let _b = s.domain.buffers@[bid];
    }
    lemma_math_well_formed_single(s, out_buf, root);
    assert(well_formed(s));
    assert(input_domain_nonempty(s)) by {
        assert(domain_assumptions(s, &w_inp) && constraints_hold(s, &w_inp));
    }
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies {
        &&& outputs_defined(s, &inp)
        &&& (forall|p: Shape|
            inside(buffer_shape(s, &inp, out_buf as int), p) ==> {
                let ev = #[trigger] out_expr_eval(s, &inp, p);
                let (b_flat, head, i, comp) = split_out_coord(sp, &inp, p);
                let xs = row_samples(s, &inp, sp, b_flat, head, i, comp);
                let exact0 = xs.fold(0, sp.seq_dim.eval(&inp), Cut::point(0real));
                let y = exact0.numerator.div(exact0.mass);
                &&& exact0.normalized() == Some(y)
                &&& y.wf() && y.abs().le(Cut::point(1real))
                &&& expr_w::denotes(ev, y)
                &&& reference_value_defined(sp.out_dtype, ev)
            })
    } by {
        assert(buffer_input_ok(s, &inp, sp.q_buf as int));
        assert(buffer_input_ok(s, &inp, sp.k_buf as int));
        assert(buffer_input_ok(s, &inp, sp.v_buf as int));
        assert(buffer_shape(s, &inp, out_buf as int) =~= buffer_shape(s, &inp, sp.q_buf as int))
            by {
            assert forall|k: int|
                0 <= k < buffer_shape(s, &inp, out_buf as int).len() implies buffer_shape(
                s,
                &inp,
                out_buf as int,
            )[k] == buffer_shape(s, &inp, sp.q_buf as int)[k] by {
                if k < r {
                    assert(sp.batch_dims@[k].matches_extent(
                        s.domain.buffers@[out_buf as int].shape@[k],
                    ));
                    assert(sp.batch_dims@[k].matches_extent(
                        s.domain.buffers@[sp.q_buf as int].shape@[k],
                    ));
                }
            }
        }
        assert(positive(buffer_shape(s, &inp, out_buf as int)));
        assert(sp.seq_dim.eval(&inp) > 0) by {
            match sp.seq_dim {
                DimSource::Const(_) => {},
                DimSource::Sym { dim_id, .. } => {
                    assert(dim_assignment_ok(s, &inp, dim_id as int));
                },
            }
        }
        assert forall|cs: Shape| inside(buffer_shape(s, &inp, sp.v_buf as int), cs) implies {
            let bits = #[trigger] tensor_bits(&inp, sp.v_buf as int, cs);
            Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
        } by {
            assert(buffer_input_ok(s, &inp, sp.v_buf as int));
        }
        assert forall|p: Shape| inside(buffer_shape(s, &inp, out_buf as int), p) implies {
            let ev = #[trigger] out_expr_eval(s, &inp, p);
            let (b_flat, head, i, comp) = split_out_coord(sp, &inp, p);
            let xs = row_samples(s, &inp, sp, b_flat, head, i, comp);
            let exact0 = xs.fold(0, sp.seq_dim.eval(&inp), Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& exact0.normalized() == Some(y)
            &&& y.wf() && y.abs().le(Cut::point(1real))
            &&& expr_w::denotes(ev, y)
            &&& reference_value_defined(sp.out_dtype, ev)
        } by {
            lemma_eval_multidim(s, &inp, sp, ast, p);
        }
        lemma_outputs_defined_single(s, &inp, out_buf);
    }
    assert(spec_valid(s));
    assert(sp.valid(s)) by {
        reveal(OnlineReduceSpec::valid);
        assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
            let seq_len = sp.seq_dim.eval(&inp);
            let bsh = eval_dims(sp.batch_dims@, &inp);
            &&& sp.seq_dim.min_val() as int <= seq_len <= sp.seq_dim.max_val() as int
            &&& seq_len % (sp.seq_dim.multiple() as int) == 0
            &&& (forall|k: int|
                0 <= k < r ==> sp.batch_dims@[k].min_val() as int <= (#[trigger] bsh[k])
                    <= sp.batch_dims@[k].max_val() as int && bsh[k] % (
                sp.batch_dims@[k].multiple() as int) == 0)
            &&& (forall|cs: Shape|
                inside(buffer_shape(s, &inp, sp.q_buf as int), cs) ==> {
                    let bits = #[trigger] tensor_bits(&inp, sp.q_buf as int, cs);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                })
            &&& (forall|cs: Shape|
                inside(buffer_shape(s, &inp, sp.k_buf as int), cs) ==> {
                    let bits = #[trigger] tensor_bits(&inp, sp.k_buf as int, cs);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                })
            &&& (forall|cs: Shape|
                inside(buffer_shape(s, &inp, sp.v_buf as int), cs) ==> {
                    let bits = #[trigger] tensor_bits(&inp, sp.v_buf as int, cs);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                })
        } by {
            assert(buffer_input_ok(s, &inp, sp.q_buf as int));
            assert(buffer_input_ok(s, &inp, sp.k_buf as int));
            assert(buffer_input_ok(s, &inp, sp.v_buf as int));
            match sp.seq_dim {
                DimSource::Const(v) => {
                    lemma_mod_self_0(v as int);
                },
                DimSource::Sym { dim_id, .. } => {
                    let d = s.domain.dims@[dim_id as int];
                    assert(d.min <= (inp.dims)(dim_id) <= d.max);
                },
            }
            let bsh = eval_dims(sp.batch_dims@, &inp);
            assert forall|k: int| 0 <= k < r implies sp.batch_dims@[k].min_val() as int <= (
            #[trigger] bsh[k]) <= sp.batch_dims@[k].max_val() as int && bsh[k] % (
            sp.batch_dims@[k].multiple() as int) == 0 by {
                match sp.batch_dims@[k] {
                    DimSource::Const(v) => {
                        lemma_mod_self_0(v as int);
                    },
                    DimSource::Sym { dim_id, .. } => {
                        let d = s.domain.dims@[dim_id as int];
                        assert(d.min <= (inp.dims)(dim_id) <= d.max);
                    },
                }
            }
        }
    }
}

} // verus!
