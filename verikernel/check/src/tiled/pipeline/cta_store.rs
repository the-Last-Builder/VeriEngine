//! Epilogue global output store transitions (`StGlobalF32` and `StGlobalF32AsBf16`)
//! for multi-stage contraction pipelines, supporting 2D/3D ranks, arbitrary output
//! buffer IDs, and identity or constant-scaled epilogues.
use super::cta_common::*;
use super::cta_inv::*;
use super::plan::*;
use super::ring_state::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::ctx::*;
use crate::tiled::dot_error::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage, TolerancePolicy};
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// `SymRegFile::agrees` is invariant under changes to `mem`, `h`, `scalar_ordinal`, `pc`, and `iv.words`.
proof fn lemma_agrees_frame_mem_h_words(
    st: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    th2: ThreadState,
    iv: IdealValues,
    iv2: IdealValues,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        th2.r == th.r && th2.rd == th.rd && th2.p == th.p && th2.f == th.f,
        iv2.regs == iv.regs,
    ensures
        st.agrees(s, l, inp, place, ctx, ec, th2, iv2),
{
    reveal(SymRegFile::agrees);
    assert forall|i: int| 0 <= i < st.f@.len() implies match eval_sym_f32(ec, #[trigger] st.f@[i]) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
            == Some(bits) && ideal_reg(th2, iv2, RegF32 { id: i as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec, st.f@[i]) ==> iv2.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        let reg = RegF32 { id: i as u32 };
        assert(ideal_reg(th2, iv2, reg) == ideal_reg(th, iv, reg));
    }
}

/// Little-endian 2-byte and 4-byte reconstruction for `le_bytes_to_bits`.
proof fn lemma_le_bytes_roundtrip(word: int, is_bf16: bool)
    requires
        if is_bf16 {
            0 <= word < 65536
        } else {
            0 <= word < 4294967296
        },
    ensures
        if is_bf16 {
            le_bytes_to_bits(seq![word % 256, word / 256]) == word
        } else {
            le_bytes_to_bits(spec_u32_le_bytes(word)) == word
        },
{
    reveal_with_fuel(le_bytes_to_bits, 5);
    if is_bf16 {
        let bs = seq![word % 256, word / 256];
        assert(bs.skip(1) =~= seq![word / 256]);
        assert(bs.skip(1).skip(1) =~= Seq::<int>::empty());
        assert(le_bytes_to_bits(bs) == (word % 256) + 256 * (word / 256));
        lemma_fundamental_div_mod(word, 256);
    } else {
        let b0 = word % 256;
        let q1 = word / 256;
        let b1 = q1 % 256;
        let q2 = word / 65536;
        let b2 = q2 % 256;
        let b3 = word / 16777216;
        let bs = spec_u32_le_bytes(word);
        assert(bs.skip(1) =~= seq![b1, b2, b3]);
        assert(bs.skip(1).skip(1) =~= seq![b2, b3]);
        assert(bs.skip(1).skip(1).skip(1) =~= seq![b3]);
        assert(bs.skip(1).skip(1).skip(1).skip(1) =~= Seq::<int>::empty());
        assert(le_bytes_to_bits(bs) == b0 + 256 * (b1 + 256 * (b2 + 256 * b3)));
        lemma_div_denominator(word, 256, 256);
        lemma_div_denominator(word, 65536, 256);
        lemma_fundamental_div_mod(word, 256);
        lemma_fundamental_div_mod(q1, 256);
        lemma_fundamental_div_mod(q2, 256);
        assert(q2 == q1 / 256 && b3 == q2 / 256);
        assert(word == b0 + 256 * (b1 + 256 * (b2 + 256 * b3))) by (nonlinear_arith)
            requires
                word == 256 * q1 + b0,
                q1 == 256 * q2 + b1,
                q2 == 256 * b3 + b2,
        ;
    }
}

/// Pure 2D / 3D row-major `offset` and `size` calculation (isolated from `PipelinePlan` quantifiers).
proof fn lemma_offset_size_2d_3d(
    is_3d: bool,
    b_sz: int,
    bv: int,
    m: int,
    n: int,
    row: int,
    col: int,
    sh: Shape,
    pos: Shape,
)
    requires
        m > 0 && n > 0 && 0 <= row < m && 0 <= col < n,
        if is_3d {
            b_sz > 0 && 0 <= bv < b_sz && sh =~= seq![b_sz, m, n] && pos =~= seq![bv, row, col]
        } else {
            sh =~= seq![m, n] && pos =~= seq![row, col]
        },
    ensures
        ({
            let flat_pos = if is_3d {
                (bv * m + row) * n + col
            } else {
                row * n + col
            };
            &&& offset(sh, pos) == flat_pos
            &&& 0 <= flat_pos < size(sh) as int
        }),
{
    reveal_with_fuel(size, 4);
    reveal_with_fuel(offset, 4);
    if !is_3d {
        let s1 = sh.skip(1);
        let s2 = s1.skip(1);
        let p1 = pos.skip(1);
        let p2 = p1.skip(1);
        assert(s1.len() == 1 && s1[0] == n && s2.len() == 0);
        assert(p1.len() == 1 && p1[0] == col && p2.len() == 0);
        assert(size(s2) == 1nat && size(s1) == (n as nat) * 1nat);
        assert(size(sh) == (m as nat) * (n as nat));
        assert(offset(s2, p2) == 0 && offset(s1, p1) == col * 1 + 0);
        assert(offset(sh, pos) == row * (n as nat) + col);
        assert(0 <= row * n + col < m * n) by (nonlinear_arith)
            requires
                0 <= row < m && 0 <= col < n,
        ;
    } else {
        let s1 = sh.skip(1);
        let s2 = s1.skip(1);
        let s3 = s2.skip(1);
        let p1 = pos.skip(1);
        let p2 = p1.skip(1);
        let p3 = p2.skip(1);
        assert(s1.len() == 2 && s1[0] == m && s1[1] == n);
        assert(s2.len() == 1 && s2[0] == n && s3.len() == 0);
        assert(p1.len() == 2 && p1[0] == row && p1[1] == col);
        assert(p2.len() == 1 && p2[0] == col && p3.len() == 0);
        assert(size(s3) == 1nat && size(s2) == (n as nat) * 1nat);
        assert(size(s1) == (m as nat) * (n as nat));
        assert(size(sh) == (b_sz as nat) * ((m as nat) * (n as nat)));
        assert(offset(s3, p3) == 0 && offset(s2, p2) == col * 1 + 0);
        assert(offset(s1, p1) == row * (n as nat) + col);
        assert(offset(sh, pos) == bv * ((m as nat) * (n as nat)) + row * (n as nat) + col);
        assert(bv * ((m as int) * (n as int)) + row * n + col == (bv * m + row) * n + col)
            by (nonlinear_arith);
        assert(0 <= (bv * m + row) * n + col < b_sz * (m * n)) by (nonlinear_arith)
            requires
                0 <= bv < b_sz && 0 <= row < m && 0 <= col < n,
        ;
    }
}

/// Pure global address bounds and alignment from aligned buffer start `b0` and flat index `flat_pos`.
proof fn lemma_ga_bounds_align(b0: int, flat_pos: int, sz: int, eb: int, ga: int, buf_end: int)
    requires
        0 <= b0 && b0 % eb == 0 && (eb == 2 || eb == 4),
        0 <= flat_pos < sz,
        ga == b0 + flat_pos * eb,
        buf_end == b0 + eb * sz,
        buf_end <= 18446744073709551616,
    ensures
        0 <= ga && ga + eb <= 18446744073709551616 && ga % eb == 0,
{
    lemma_fundamental_div_mod(b0, eb);
    let q0 = b0 / eb;
    assert(ga == (q0 + flat_pos) * eb) by (nonlinear_arith)
        requires
            b0 == eb * q0 + b0 % eb && b0 % eb == 0,
            ga == b0 + flat_pos * eb,
    ;
    lemma_mod_multiples_basic(q0 + flat_pos, eb);
    assert(0 <= ga && ga + eb <= 18446744073709551616) by (nonlinear_arith)
        requires
            0 <= b0 && (eb == 2 || eb == 4),
            ga == b0 + flat_pos * eb,
            0 <= flat_pos < sz,
            buf_end == b0 + eb * sz && buf_end <= 18446744073709551616,
    ;
}

/// Pure algebraic identity `elem.eval(inp, ctx) * eb + extra_bytes == flat_pos * eb`.
proof fn lemma_store_elem_eval_eq(
    is_3d: bool,
    bv: int,
    m: int,
    n: int,
    row: int,
    col: int,
    dr: int,
    dc: int,
    eb: int,
    elem_eval: int,
    extra_bytes: int,
)
    requires
        if is_3d {
            elem_eval == (bv * m + (row - dr)) * n + (col - dc)
        } else {
            elem_eval == (row - dr) * n + (col - dc)
        },
        (dr == 0 && extra_bytes == dc * eb) || (dr > 0 && extra_bytes == (dr * n + dc) * eb),
    ensures
        ({
            let flat_pos = if is_3d {
                (bv * m + row) * n + col
            } else {
                row * n + col
            };
            elem_eval * eb + extra_bytes == flat_pos * eb
        }),
{
    let flat_pos = if is_3d {
        (bv * m + row) * n + col
    } else {
        row * n + col
    };
    assert(elem_eval == flat_pos - dr * n - dc) by (nonlinear_arith)
        requires
            if is_3d {
                elem_eval == (bv * m + (row - dr)) * n + (col - dc) && flat_pos == (bv * m + row)
                    * n + col
            } else {
                elem_eval == (row - dr) * n + (col - dc) && flat_pos == row * n + col
            },
    ;
    assert(elem_eval * eb + extra_bytes == flat_pos * eb) by (nonlinear_arith)
        requires
            elem_eval == flat_pos - dr * n - dc,
            (dr == 0 && extra_bytes == dc * eb) || (dr > 0 && extra_bytes == (dr * n + dc) * eb),
    ;
}

/// Extract scalar geometry, binding, and `GlobalOutAddr` facts for epilogue store site `si`.
proof fn lemma_store_addr_facts(pctx: PipelineStepCtx, t: int, si: int)
    requires
        pctx.valid_env(),
        0 <= t < pctx.plan.rl.num_threads as int,
        0 <= si < pctx.plan.kind.num_acc() as int,
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let base = pctx.vc.base;
            let plan = &pctx.plan;
            let members = pctx.members();
            let ctx = members[t];
            let ctx0 = members[0];
            let out_buf = plan.cs.out_buf;
            let eb = element::width(plan.cs.out_dtype) as int;
            let m = plan.cs.m_dim.eval(inp);
            let n = plan.cs.n_dim.eval(inp);
            let sh = buffer_shape(s, inp, out_buf as int);
            let st = plan.store_sites@[si];
            let ai = st.acc_idx as nat;
            let sym = plan.sym_at@[st.pc as int];
            let (want_r, want_c) = plan.kind.acc_offset(ai);
            let want_warp_mul: u32 = match plan.kind {
                PipelineKind::WgmmaSs { .. } => 16u32,
                PipelineKind::MmaSync { .. } => 0u32,
            };
            &&& match plan.kind {
                PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m
                    == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32
                    || n_dim == 64),
                PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32 && (
                m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                    && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels,
            }
            &&& ctx.params_u64 == base.params_u64 && ctx.coords.tid_x as int == t
            &&& ctx.coords.lane_id as int == t % 32
            &&& plan.rl.m_axis.eval(ctx) == plan.rl.m_axis.eval(ctx0)
            &&& plan.rl.n_axis.eval(ctx) == plan.rl.n_axis.eval(ctx0)
            &&& plan.env_matches() && input_valid(s, inp) && plan.rl.out_buf == out_buf
            &&& (out_buf as int) < s.domain.buffers@.len()
            &&& buffer_dtype_at(s, out_buf as int) == plan.cs.out_dtype
            &&& (plan.cs.out_dtype is Bf16 || plan.cs.out_dtype is F32) && (eb == 2 || eb == 4)
            &&& buffer_interval(s, l, inp, base, out_buf)
            &&& match plan.rl.batch_dim {
                None => plan.cs.batch_dims@.len() == 0 && sh =~= seq![m, n],
                Some((ba, bd)) => plan.cs.batch_dims@.len() == 1 && plan.cs.batch_dims@[0] == bd
                    && ba.eval(ctx) == ba.eval(ctx0) && sh =~= seq![bd.eval(inp), m, n] && 0
                    <= ba.eval(ctx0) < bd.eval(inp),
            }
            &&& 0 <= plan.rl.m_axis.eval(ctx0)
            &&& (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int) <= m
            &&& 0 <= plan.rl.n_axis.eval(ctx0)
            &&& (plan.rl.n_axis.eval(ctx0) + 1) * (plan.rl.tile_n as int) <= n
            &&& ai < plan.kind.num_acc() && (st.addr_rd.id as int) < sym.rd@.len()
            &&& match sym.rd@[st.addr_rd.id as int] {
                SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                    let dr = want_r - (elem.row.extra_row as int);
                    let dc = want_c - (elem.col.extra_col as int);
                    &&& buf_id == out_buf && elem_bytes == plan.env.out_elem_bytes
                    &&& flat_out_in_bounds_spec(plan.env, elem)
                    &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                    &&& elem.col.use_pair
                    &&& dr >= 0 && dc >= 0
                    &&& if dr == 0 {
                        extra_bytes as int == dc * eb
                    } else {
                        match plan.cs.n_dim {
                            DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int) + dc)
                                * eb,
                            _ => false,
                        }
                    }
                },
                _ => false,
            }
        }),
{
    lemma_pipeline_ctx_elim(pctx);
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let mem = pctx.vc.mem;
    let choices = pctx.vc.choices;
    let svc = pctx.vc.svc;
    let plan = &pctx.plan;
    let c = pctx.c;
    let members = pctx.members();
    let ctx = members[t];
    let ctx0 = members[0];
    let out_buf = plan.cs.out_buf;
    let m = plan.cs.m_dim.eval(inp);
    let n = plan.cs.n_dim.eval(inp);
    let sh = buffer_shape(s, inp, out_buf as int);
    assert(match plan.kind {
        PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m == 64
            && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
        PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32 && (m_panels
            == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
            && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels,
    } && ctx.params_u64 == base.params_u64 && ctx.coords.tid_x as int == t
        && ctx.coords.lane_id as int == t % 32 && plan.rl.m_axis.eval(ctx) == plan.rl.m_axis.eval(
        ctx0,
    ) && plan.rl.n_axis.eval(ctx) == plan.rl.n_axis.eval(ctx0) && match plan.rl.batch_dim {
        None => true,
        Some((ba, _)) => ba.eval(ctx) == ba.eval(ctx0),
    }) by {
        lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    }
    assert(plan.env_matches() && input_valid(s, inp) && plan.rl.out_buf == out_buf && (
    out_buf as int) < s.domain.buffers@.len() && buffer_dtype_at(s, out_buf as int)
        == plan.cs.out_dtype && (plan.cs.out_dtype is Bf16 || plan.cs.out_dtype is F32)
        && buffer_interval(s, l, inp, base, out_buf) && match plan.rl.batch_dim {
        None => plan.cs.batch_dims@.len() == 0 && sh =~= seq![m, n],
        Some((ba, bd)) => plan.cs.batch_dims@.len() == 1 && plan.cs.batch_dims@[0] == bd && sh
            =~= seq![bd.eval(inp), m, n] && 0 <= ba.eval(ctx0) < bd.eval(inp),
    } && 0 <= plan.rl.m_axis.eval(ctx0) && (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int)
        <= m && 0 <= plan.rl.n_axis.eval(ctx0) && (plan.rl.n_axis.eval(ctx0) + 1) * (
    plan.rl.tile_n as int) <= n) by {
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        let inp_v = *inp;
        assert(input_valid(s, &inp_v));
        match plan.rl.batch_dim {
            None => {
                assert(plan.cs.batch_dims@.len() == 0);
                assert(eval_dims(plan.cs.batch_dims@, &inp_v) =~= Seq::<int>::empty());
                assert(sh =~= seq![m, n]);
            },
            Some((ba, bd)) => {
                assert(plan.cs.batch_dims@.len() == 1 && plan.cs.batch_dims@[0] == bd);
                assert(eval_dims(plan.cs.batch_dims@, &inp_v) =~= seq![bd.eval(&inp_v)]);
                assert(sh =~= seq![bd.eval(&inp_v), m, n]);
            },
        }
    }
    assert(plan.store_sites@[si].acc_idx < plan.kind.num_acc() && (
    plan.store_sites@[si].addr_rd.id as int)
        < plan.sym_at@[plan.store_sites@[si].pc as int].rd@.len()
        && match plan.sym_at@[plan.store_sites@[si].pc as int].rd@[plan.store_sites@[si].addr_rd.id as int] {
        SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
            let (want_r, want_c) = plan.kind.acc_offset(plan.store_sites@[si].acc_idx as nat);
            let eb = element::width(plan.cs.out_dtype) as int;
            let want_warp_mul: u32 = match plan.kind {
                PipelineKind::WgmmaSs { .. } => 16u32,
                PipelineKind::MmaSync { .. } => 0u32,
            };
            let dr = want_r - (elem.row.extra_row as int);
            let dc = want_c - (elem.col.extra_col as int);
            &&& buf_id == out_buf && elem_bytes == plan.env.out_elem_bytes
            &&& flat_out_in_bounds_spec(plan.env, elem)
            &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad && elem.col.use_pair
            &&& dr >= 0 && dc >= 0
            &&& if dr == 0 {
                extra_bytes as int == dc * eb
            } else {
                match plan.cs.n_dim {
                    DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int) + dc) * eb,
                    _ => false,
                }
            }
        },
        _ => false,
    }) by {
        reveal(PipelinePlan::sites_valid);
        let _ = plan.store_sites@[si];
    }
}

proof fn lemma_store_elem_flat_pos(
    inp: &InputState,
    ctx0: ThreadContext,
    ctx: ThreadContext,
    plan: &PipelinePlan,
    sh: Seq<int>,
    t: int,
    ai: nat,
    elem: FlatOutSpec,
    extra_bytes: u64,
) -> (flat_pos: int)
    requires
        ({
            let rl = plan.rl;
            let kind = plan.kind;
            let m_dim = plan.cs.m_dim;
            let n_dim = plan.cs.n_dim;
            let out_dtype = plan.cs.out_dtype;
            &&& 0 <= t < rl.num_threads as int
            &&& ai < kind.num_acc()
            &&& (out_dtype is Bf16 || out_dtype is F32)
            &&& match kind {
                PipelineKind::WgmmaSs { n_dim: nd, .. } => rl.num_threads == 128 && rl.tile_m == 64
                    && rl.tile_n == nd && (nd == 8 || nd == 16 || nd == 32 || nd == 64),
                PipelineKind::MmaSync { m_panels, n_panels, .. } => rl.num_threads == 32 && (
                m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                    && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
            }
            &&& ctx.coords.tid_x as int == t && ctx.coords.lane_id as int == t % 32
            &&& rl.m_axis.eval(ctx) == rl.m_axis.eval(ctx0)
            &&& rl.n_axis.eval(ctx) == rl.n_axis.eval(ctx0)
            &&& ({
                let m = m_dim.eval(inp);
                let n = n_dim.eval(inp);
                &&& match rl.batch_dim {
                    None => sh =~= seq![m, n] && elem.batch_axis is None,
                    Some((ba, bd)) => sh =~= seq![bd.eval(inp), m, n] && 0 <= ba.eval(ctx0)
                        < bd.eval(inp) && ba.eval(ctx) == ba.eval(ctx0) && elem.batch_axis == Some(
                        ba,
                    ),
                }
                &&& 0 <= rl.m_axis.eval(ctx0)
                &&& (rl.m_axis.eval(ctx0) + 1) * (rl.tile_m as int) <= m
                &&& 0 <= rl.n_axis.eval(ctx0)
                &&& (rl.n_axis.eval(ctx0) + 1) * (rl.tile_n as int) <= n
            })
            &&& elem.m_dim == m_dim && elem.n_dim == n_dim
            &&& elem.row.axis == rl.m_axis && elem.row.tile == rl.tile_m && elem.row.use_quad
            &&& elem.row.warp_mul == (match kind {
                PipelineKind::WgmmaSs { .. } => 16u32,
                PipelineKind::MmaSync { .. } => 0u32,
            })
            &&& elem.col.axis == rl.n_axis && elem.col.tile == rl.tile_n && elem.col.use_pair
            &&& ({
                let (want_r, want_c) = kind.acc_offset(ai);
                let eb = element::width(out_dtype) as int;
                let dr = want_r - (elem.row.extra_row as int);
                let dc = want_c - (elem.col.extra_col as int);
                &&& dr >= 0 && dc >= 0
                &&& if dr == 0 {
                    extra_bytes as int == dc * eb
                } else {
                    match n_dim {
                        DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int) + dc) * eb,
                        _ => false,
                    }
                }
            })
        }),
    ensures
        ({
            let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
            let eb = element::width(plan.cs.out_dtype) as int;
            &&& inside(sh, pos)
            &&& offset(sh, pos) == flat_pos
            &&& 0 <= flat_pos < size(sh) as int
            &&& elem.eval(inp, ctx) * eb + (extra_bytes as int) == flat_pos * eb
        }),
{
    let rl = plan.rl;
    let kind = plan.kind;
    let m_dim = plan.cs.m_dim;
    let n_dim = plan.cs.n_dim;
    let out_dtype = plan.cs.out_dtype;
    let eb = element::width(out_dtype) as int;
    let m = m_dim.eval(inp);
    let n = n_dim.eval(inp);
    let (want_r, want_c) = kind.acc_offset(ai);
    let (r_loc, c_loc) = acc_local_coord(kind, t, ai);
    let row = rl.m_axis.eval(ctx0) * (rl.tile_m as int) + r_loc;
    let col = rl.n_axis.eval(ctx0) * (rl.tile_n as int) + c_loc;
    lemma_local_coord_injective(kind, rl, t, ai);
    assert(0 <= row < m && 0 <= col < n) by (nonlinear_arith)
        requires
            0 <= rl.m_axis.eval(ctx0),
            (rl.m_axis.eval(ctx0) + 1) * (rl.tile_m as int) <= m,
            0 <= r_loc < rl.tile_m as int,
            row == rl.m_axis.eval(ctx0) * (rl.tile_m as int) + r_loc,
            0 <= rl.n_axis.eval(ctx0),
            (rl.n_axis.eval(ctx0) + 1) * (rl.tile_n as int) <= n,
            0 <= c_loc < rl.tile_n as int,
            col == rl.n_axis.eval(ctx0) * (rl.tile_n as int) + c_loc,
    ;
    let pos = acc_global_pos(rl, kind, ctx0, t, ai);
    assert(inside(sh, pos));
    let dr = want_r - (elem.row.extra_row as int);
    let dc = want_c - (elem.col.extra_col as int);
    assert(elem.row.eval(ctx) == row - dr && elem.col.eval(ctx) == col - dc) by {
        match kind {
            PipelineKind::WgmmaSs { .. } => {
                assert((t / 32) * 16 == 16 * (t / 32));
            },
            PipelineKind::MmaSync { .. } => {
                assert((t / 32) * 0 == 0);
            },
        }
    }
    let flat_pos: int = match rl.batch_dim {
        None => row * n + col,
        Some((ba, _)) => (ba.eval(ctx0) * m + row) * n + col,
    };
    match rl.batch_dim {
        None => {
            lemma_offset_size_2d_3d(false, 1, 0, m, n, row, col, sh, pos);
            assert(elem.eval(inp, ctx) == (row - dr) * n + (col - dc));
            lemma_store_elem_eval_eq(
                false,
                0,
                m,
                n,
                row,
                col,
                dr,
                dc,
                eb,
                elem.eval(inp, ctx),
                extra_bytes as int,
            );
        },
        Some((ba, bd)) => {
            let bv = ba.eval(ctx0);
            lemma_offset_size_2d_3d(true, bd.eval(inp), bv, m, n, row, col, sh, pos);
            assert(elem.eval(inp, ctx) == (bv * m + (row - dr)) * n + (col - dc));
            lemma_store_elem_eval_eq(
                true,
                bv,
                m,
                n,
                row,
                col,
                dr,
                dc,
                eb,
                elem.eval(inp, ctx),
                extra_bytes as int,
            );
        },
    }
    flat_pos
}

proof fn lemma_store_addr_eq_body(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    place: Placement,
    ctx0: ThreadContext,
    ctx: ThreadContext,
    plan: &PipelinePlan,
    t: int,
    si: int,
    ec: SymEvalCtx,
)
    requires
        0 <= t < plan.rl.num_threads as int,
        0 <= si < plan.kind.num_acc() as int,
        ({
            let out_buf = plan.cs.out_buf;
            let eb = element::width(plan.cs.out_dtype) as int;
            let m = plan.cs.m_dim.eval(inp);
            let n = plan.cs.n_dim.eval(inp);
            let sh = buffer_shape(s, inp, out_buf as int);
            let st = plan.store_sites@[si];
            let ai = st.acc_idx as nat;
            let sym = plan.sym_at@[st.pc as int];
            let (want_r, want_c) = plan.kind.acc_offset(ai);
            let want_warp_mul: u32 = match plan.kind {
                PipelineKind::WgmmaSs { .. } => 16u32,
                PipelineKind::MmaSync { .. } => 0u32,
            };
            &&& match plan.kind {
                PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m
                    == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32
                    || n_dim == 64),
                PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32 && (
                m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                    && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels,
            }
            &&& plan.env_matches()
            &&& plan.rl.out_buf == out_buf
            &&& (out_buf as int) < s.domain.buffers@.len()
            &&& buffer_dtype_at(s, out_buf as int) == plan.cs.out_dtype
            &&& (plan.cs.out_dtype is Bf16 || plan.cs.out_dtype is F32)
            &&& buffer_interval(s, l, inp, base, out_buf)
            &&& ctx.params_u64 == base.params_u64
            &&& ctx.coords.tid_x as int == t && ctx.coords.lane_id as int == t % 32
            &&& plan.rl.m_axis.eval(ctx) == plan.rl.m_axis.eval(ctx0)
            &&& plan.rl.n_axis.eval(ctx) == plan.rl.n_axis.eval(ctx0)
            &&& match plan.rl.batch_dim {
                None => plan.cs.batch_dims@.len() == 0 && sh =~= seq![m, n],
                Some((ba, bd)) => plan.cs.batch_dims@.len() == 1 && plan.cs.batch_dims@[0] == bd
                    && sh =~= seq![bd.eval(inp), m, n] && 0 <= ba.eval(ctx0) < bd.eval(inp)
                    && ba.eval(ctx) == ba.eval(ctx0),
            }
            &&& 0 <= plan.rl.m_axis.eval(ctx0)
            &&& (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int) <= m
            &&& 0 <= plan.rl.n_axis.eval(ctx0)
            &&& (plan.rl.n_axis.eval(ctx0) + 1) * (plan.rl.tile_n as int) <= n
            &&& ai < plan.kind.num_acc() && (st.addr_rd.id as int) < sym.rd@.len()
            &&& match sym.rd@[st.addr_rd.id as int] {
                SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                    let dr = want_r - (elem.row.extra_row as int);
                    let dc = want_c - (elem.col.extra_col as int);
                    &&& buf_id == out_buf && elem_bytes == plan.env.out_elem_bytes
                    &&& flat_out_in_bounds_spec(plan.env, elem)
                    &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                    &&& elem.col.use_pair
                    &&& dr >= 0 && dc >= 0
                    &&& if dr == 0 {
                        extra_bytes as int == dc * eb
                    } else {
                        match plan.cs.n_dim {
                            DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int) + dc)
                                * eb,
                            _ => false,
                        }
                    }
                },
                _ => false,
            }
        }),
    ensures
        ({
            let st = plan.store_sites@[si];
            let ai = st.acc_idx as nat;
            let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
            let out_buf = plan.cs.out_buf;
            let ga = cell_address(s, inp, base, out_buf, pos);
            let eb = element::width(plan.cs.out_dtype) as int;
            &&& (st.addr_rd.id as int) < plan.sym_at@[st.pc as int].rd@.len()
            &&& eval_sym_u64(
                l,
                inp,
                place,
                ctx,
                ec,
                plan.sym_at@[st.pc as int].rd@[st.addr_rd.id as int],
            ) == Some(ga)
            &&& inside(buffer_shape(s, inp, out_buf as int), pos)
            &&& cell(s, inp, out_buf, pos)
            &&& 0 <= ga && ga + eb <= 18446744073709551616 && ga % eb == 0
        }),
{
    let out_buf = plan.cs.out_buf;
    let eb = element::width(plan.cs.out_dtype) as int;
    let sh = buffer_shape(s, inp, out_buf as int);
    let st = plan.store_sites@[si];
    let ai = st.acc_idx as nat;
    let sym = plan.sym_at@[st.pc as int];
    let (elem, extra_bytes) = match sym.rd@[st.addr_rd.id as int] {
        SymU64::GlobalOutAddr { elem, extra_bytes, .. } => (elem, extra_bytes),
        _ => (
            FlatOutSpec {
                batch_axis: None,
                m_dim: DimSource::Const(1),
                n_dim: DimSource::Const(1),
                row: ThreadRowSpec {
                    axis: GridAxis::X,
                    tile: 1,
                    warp_mul: 0,
                    use_quad: false,
                    extra_row: 0,
                },
                col: ThreadColSpec { axis: GridAxis::X, tile: 1, use_pair: false, extra_col: 0 },
            },
            0u64,
        ),
    };
    let flat_pos = lemma_store_elem_flat_pos(inp, ctx0, ctx, plan, sh, t, ai, elem, extra_bytes);
    let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
    assert(inside(sh, pos) && cell(s, inp, out_buf, pos));
    let b0 = base.params_u64[out_buf] as int;
    assert(ctx.params_u64 == base.params_u64 && ctx.params_u64[out_buf] as int == b0);
    let ga = cell_address(s, inp, base, out_buf, pos);
    assert(ga == b0 + flat_pos * eb) by {
        assert(offset(sh, pos) == flat_pos);
        assert(buffer_dtype_at(s, out_buf as int) == plan.cs.out_dtype);
        if plan.cs.out_dtype is Bf16 {
            assert(eb == 2 && ga == b0 + 2 * flat_pos);
            assert(2 * flat_pos == flat_pos * 2) by (nonlinear_arith);
        } else {
            assert(eb == 4 && ga == b0 + 4 * flat_pos);
            assert(4 * flat_pos == flat_pos * 4) by (nonlinear_arith);
        }
    }
    assert(eval_sym_u64(l, inp, place, ctx, ec, sym.rd@[st.addr_rd.id as int]) == Some(ga)) by {
        assert(sym.rd@[st.addr_rd.id as int] == (SymU64::GlobalOutAddr {
            buf_id: out_buf,
            elem,
            elem_bytes: plan.env.out_elem_bytes,
            extra_bytes,
        }));
        assert(plan.env.out_elem_bytes as int == eb && ctx.params_u64.dom().contains(out_buf));
    }
    let sz = size(sh) as int;
    assert(buffer_end(s, inp, base, out_buf) == b0 + eb * sz && buffer_end(s, inp, base, out_buf)
        <= 18446744073709551616) by {
        if plan.cs.out_dtype is Bf16 {
            assert(eb == 2 && buffer_end(s, inp, base, out_buf) == b0 + 2 * sz);
        } else {
            assert(eb == 4 && buffer_end(s, inp, base, out_buf) == b0 + 4 * sz);
        }
    }
    lemma_ga_bounds_align(b0, flat_pos, sz, eb, ga, buffer_end(s, inp, base, out_buf));
}

/// Resolve an epilogue `OutStoreSite`'s `GlobalOutAddr` to the exact `cell_address` of
/// `acc_global_pos(plan.rl, plan.kind, members[0], t, ai)` and verify bounds & alignment.
proof fn lemma_store_addr_eq(pctx: PipelineStepCtx, t: int, si: int, ec: SymEvalCtx)
    requires
        pctx.valid_env(),
        0 <= t < pctx.plan.rl.num_threads as int,
        0 <= si < pctx.plan.kind.num_acc() as int,
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let base = pctx.vc.base;
            let plan = &pctx.plan;
            let members = pctx.members();
            let place = pctx.place();
            let st = plan.store_sites@[si];
            let ai = st.acc_idx as nat;
            let pos = acc_global_pos(plan.rl, plan.kind, members[0], t, ai);
            let out_buf = plan.cs.out_buf;
            let ga = cell_address(s, inp, base, out_buf, pos);
            let eb = element::width(plan.cs.out_dtype) as int;
            &&& (st.addr_rd.id as int) < plan.sym_at@[st.pc as int].rd@.len()
            &&& eval_sym_u64(
                l,
                inp,
                place,
                members[t],
                ec,
                plan.sym_at@[st.pc as int].rd@[st.addr_rd.id as int],
            ) == Some(ga)
            &&& inside(buffer_shape(s, inp, out_buf as int), pos)
            &&& cell(s, inp, out_buf, pos)
            &&& 0 <= ga && ga + eb <= 18446744073709551616 && ga % eb == 0
        }),
{
    lemma_store_addr_facts(pctx, t, si);
    let members = pctx.members();
    let place = pctx.place();
    lemma_store_addr_eq_body(
        &pctx.vc.s,
        &pctx.vc.l,
        &pctx.vc.inp,
        pctx.vc.base,
        place,
        members[0],
        members[t],
        &pctx.plan,
        t,
        si,
        ec,
    );
}

/// Prove numerical tolerance, finite reference storability, and ideal agreement for one stored element.
proof fn lemma_store_value_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    g: PipeGhost,
    t: int,
    ai_u32: u32,
    num_iters: nat,
    f_bits: int,
    f_cut: Cut,
)
    requires
        plan.geo_valid(s, l),
        input_valid(s, inp),
        0 <= t < plan.rl.num_threads as int,
        (ai_u32 as nat) < plan.kind.num_acc(),
        g.acc_words.len() == plan.rl.num_threads as nat && g.acc_words[t].len()
            == plan.kind.num_acc(),
        g.acc_ideals.len() == plan.rl.num_threads as nat && g.acc_ideals[t].len()
            == plan.kind.num_acc(),
        g.acc_steps.len() == plan.rl.num_threads as nat && g.acc_steps[t].len()
            == plan.kind.num_acc(),
        num_iters == (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
        g.acc_steps[t][ai_u32 as int] == num_iters * plan.kind.k_steps(),
        plan.rl.tile_k as nat == 16nat * plan.kind.k_steps(),
        acc_elem_ok(plan, inp, ctx0, g, t, ai_u32 as int),
        inside(
            buffer_shape(s, inp, plan.cs.out_buf as int),
            acc_global_pos(plan.rl, plan.kind, ctx0, t, ai_u32 as nat),
        ),
        ({
            let ec = thread_eval_ctx(l, inp, plan, g, t);
            let exp_f = match plan.env.scale_bits {
                None => SymF32::Acc(ai_u32),
                Some(sb) => SymF32::ScaledAcc { idx: ai_u32, factor_bits: sb },
            };
            eval_sym_f32(ec, exp_f) == Some((f_bits, f_cut))
        }),
    ensures
        ({
            let ai = ai_u32 as nat;
            let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
            let batch = cta_batch_prefix(plan.rl, ctx0);
            let (r_loc, c_loc) = acc_local_coord(plan.kind, t, ai);
            let row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
            let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
            let k_full = plan.cs.k_dim.eval(inp) as nat;
            let raw = contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                batch,
                row,
                col,
                k_full,
            );
            let ideal_c = plan.cs.epilogue.apply_cut(Cut::point(raw));
            let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            let pol = TolerancePolicy::Bounded {
                abs_tol: plan.cs.abs_tol,
                rel_tol: plan.cs.rel_tol,
                scale: plan.cs.scale,
            };
            &&& f_cut == ideal_c
            &&& Storage::F32.finite(f_bits)
            &&& reference_finite_storable(plan.cs.out_dtype, ref_v)
            &&& quantity::agrees(ref_v, Some(ideal_c))
            &&& if plan.cs.out_dtype is Bf16 {
                &&& (exists|b16: int| #[trigger] cvt_rn_bf16_f32(l.target_arch, f_bits).allows(b16))
                &&& (forall|b16: int| #[trigger]
                    cvt_rn_bf16_f32(l.target_arch, f_bits).allows(b16) ==> Storage::Bf16.finite(b16)
                        && value_within(&pol, Storage::Bf16.decode(b16), ref_v))
            } else {
                value_within(&pol, Storage::F32.decode(f_bits), ref_v)
            }
        }),
{
    let ai = ai_u32 as nat;
    let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
    let batch = cta_batch_prefix(plan.rl, ctx0);
    let (r_loc, c_loc) = acc_local_coord(plan.kind, t, ai);
    let row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
    let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
    let k_full = plan.cs.k_dim.eval(inp) as nat;
    let stp = g.acc_steps[t][ai as int];
    let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
    let scale_abs = match plan.cs.epilogue {
        EpilogueOp::Identity => CoreDy { m: 1, e: 0 },
        EpilogueOp::Scale { factor } => CoreDy {
            m: if factor.m < 0 {
                (-factor.m) as i128
            } else {
                factor.m
            },
            e: factor.e,
        },
    };
    let ev = out_expr_eval(s, inp, pos);
    let raw = contraction_exact_real(
        inp,
        plan.cs.lhs_buf as int,
        plan.cs.rhs_buf as int,
        batch,
        row,
        col,
        k_full,
    );
    let raw_cut = Cut::point(raw);
    let ideal_c = plan.cs.epilogue.apply_cut(raw_cut);
    assert(plan.cs.k_dim.eval(inp) % (plan.rl.tile_k as int) == 0 && plan.rl.tile_k > 0
        && plan.cs.k_dim.eval(inp) >= plan.rl.tile_k as int) by {
        reveal(PipelinePlan::geo_valid);
        let inp_v = *inp;
        assert(input_valid(s, &inp_v));
    }
    assert((plan.cs.out_dtype is Bf16 || plan.cs.out_dtype is F32) && plan.env_matches()
        && plan.err.sound(
        l.target_arch,
        plan.cs.bound_lhs,
        plan.cs.bound_rhs,
        plan.cs.out_dtype,
        plan.cs.k_dim.max_val(),
        plan.cs.abs_tol,
        has_scale,
        scale_abs,
    ) && plan.cs.out_dtype == buffer_dtype_at(s, plan.cs.out_buf as int) && resolved_policy(
        s,
        plan.cs.out_buf as int,
    ) == Some(
        TolerancePolicy::Bounded {
            abs_tol: plan.cs.abs_tol,
            rel_tol: plan.cs.rel_tol,
            scale: plan.cs.scale,
        },
    )) by {
        reveal(PipelinePlan::geo_valid);
    }
    assert(batch =~= pos.subrange(0, plan.cs.batch_dims@.len() as int) && ev is Real
        && ev->Real_0.valid && ev->Real_0.mag >= 0real && ev->Real_0.x
        == plan.cs.epilogue.apply_real(raw)) by {
        reveal(PipelinePlan::geo_valid);
        let inp_v = *inp;
        assert(input_valid(s, &inp_v));
        match plan.rl.batch_dim {
            None => assert(plan.cs.batch_dims@.len() == 0),
            Some(_) => assert(plan.cs.batch_dims@.len() == 1),
        }
        let bsh = eval_dims(plan.cs.batch_dims@, &inp_v);
        assert(buffer_shape(s, &inp_v, plan.cs.out_buf as int) == bsh.push(
            plan.cs.m_dim.eval(&inp_v),
        ).push(plan.cs.n_dim.eval(&inp_v)));
        assert(inside(bsh.push(plan.cs.m_dim.eval(&inp_v)).push(plan.cs.n_dim.eval(&inp_v)), pos));
        assert(ev == out_expr_eval(s, &inp_v, pos));
        assert(pos.subrange(0, plan.cs.batch_dims@.len() as int) =~= batch);
        assert(pos[plan.cs.batch_dims@.len() as int] == row && pos[(plan.cs.batch_dims@.len()
            + 1) as int] == col);
    }
    lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
    assert(16nat * stp == k_full) by (nonlinear_arith)
        requires
            stp == num_iters * plan.kind.k_steps(),
            plan.rl.tile_k as nat == 16nat * plan.kind.k_steps(),
            plan.cs.k_dim.eval(inp) == (plan.rl.tile_k as int) * (num_iters as int),
            k_full == plan.cs.k_dim.eval(inp) as nat,
    ;
    let exact_out = ev->Real_0.x;
    let exact_mag = ev->Real_0.mag;
    assert(ev == Value::Real(Number { x: exact_out, mag: exact_mag, valid: true }));
    let w = g.acc_words[t][ai as int];
    let ec = thread_eval_ctx(l, inp, plan, g, t);
    assert(ec.acc_words[ai as int] == w && ec.acc_ideals[ai as int] == raw_cut);
    match (plan.cs.epilogue, plan.env.scale_bits) {
        (EpilogueOp::Identity, None) => {
            assert(f_bits == w && f_cut == raw_cut && ideal_c == raw_cut);
            assert(quantity::agrees(ev, Some(ideal_c)));
            let bm = real_dy(plan.err.block_mag);
            let es = real_dy(plan.err.eps_step);
            let mc = real_dy(plan.err.mag_cap);
            let omc = real_dy(plan.err.out_mag_cap);
            let ar = abs(raw);
            let aw = abs(Storage::F32.decode(w));
            let ad = abs(Storage::F32.decode(w) - raw);
            assert(ar <= omc && aw <= omc && ad <= (plan.err.steps_max as real) * es)
                by (nonlinear_arith)
                requires
                    0 <= stp <= plan.err.steps_max,
                    bm >= 0real && es >= 0real && mc >= 0real && omc >= 0real,
                    ar <= (stp as real) * bm,
                    ad <= (stp as real) * es,
                    (plan.err.steps_max as real) * bm + (plan.err.steps_max as real) * es + bm
                        <= mc,
                    1real * mc + 0real <= omc,
                    aw <= ar + ad,
            ;
            lemma_dot_output_ok(
                &plan.err,
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                plan.cs.rel_tol,
                plan.cs.scale,
                false,
                scale_abs,
                f_bits,
                exact_out,
                exact_mag,
            );
        },
        (EpilogueOp::Scale { factor }, Some(sb)) => {
            assert(Storage::F32.finite(sb as int) && Storage::F32.decode(sb as int) == real_dy(
                factor,
            ));
            assert(abs(Storage::F32.decode(sb as int)) == real_dy(scale_abs)) by {
                lemma_dy_scale(factor);
                lemma_dy_scale(scale_abs);
                verimath_check::model_proofs::rounding::lemma_scale(factor.e as int);
                let rf = real_dy(factor);
                let rs = real_dy(scale_abs);
                let pw = two(factor.e as int);
                if factor.m < 0 {
                    assert(rf < 0real && rs == -rf) by (nonlinear_arith)
                        requires
                            rf == (factor.m as real) * pw,
                            rs == ((-factor.m) as real) * pw,
                            pw > 0real && factor.m < 0,
                    ;
                } else {
                    assert(rf >= 0real && rs == rf) by (nonlinear_arith)
                        requires
                            rf == (factor.m as real) * pw,
                            rs == (factor.m as real) * pw,
                            pw > 0real && factor.m >= 0,
                    ;
                }
            }
            let y_bits = lemma_dot_scale_step(
                &plan.err,
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                scale_abs,
                sb as int,
                stp,
                w,
                raw,
            );
            assert(f_bits == y_bits) by {
                assert(mul_rn_f32(l.target_arch, w, sb as int) == ScalarResult::Finite(
                    set![y_bits],
                ));
                assert(exists|y: int|
                    mul_rn_f32(l.target_arch, w, sb as int) == ScalarResult::Finite(set![y]));
                let sw = scaled_word_for(l.target_arch, w, Some(sb));
                assert(mul_rn_f32(l.target_arch, w, sb as int) == ScalarResult::Finite(set![sw]));
                assert(set![sw] == set![y_bits]);
                assert(set![sw].contains(sw));
                assert(set![y_bits].contains(sw));
                assert(f_bits == ec.scaled_words[ai as int] && ec.scaled_words[ai as int] == sw);
            }
            ring::lemma_mul_points(real_dy(factor), raw);
            ring::lemma_mul_points(raw, real_dy(factor));
            assert(real_dy(factor) * raw == raw * real_dy(factor)) by (nonlinear_arith);
            assert(f_cut == ec.scaled_ideals[ai as int]);
            assert(ec.scaled_ideals[ai as int] == raw_cut.mul(Cut::point(real_dy(factor))));
            assert(f_cut == ideal_c && ideal_c == Cut::point(exact_out));
            assert(quantity::agrees(ev, Some(ideal_c)));
            lemma_dot_output_ok(
                &plan.err,
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                plan.cs.rel_tol,
                plan.cs.scale,
                true,
                scale_abs,
                f_bits,
                exact_out,
                exact_mag,
            );
        },
        _ => {},
    }
}

/// Execute one `StGlobalF32` or `StGlobalF32AsBf16` single-thread CTA step and extract its event.
proof fn lemma_store_step_exec(
    pctx: PipelineStepCtx,
    pre: CtaState,
    t: int,
    out_dtype: Storage,
    addr_rd: Reg64,
    val_f: RegF32,
    ga: int,
    f_bits: int,
    ideal_c: Cut,
) -> (res: (CtaState, MemoryEvent, int))
    requires
        ({
            let l = &pctx.vc.l;
            let lines = pctx.lines();
            let members = pctx.members();
            &&& 0 <= t < members.len()
            &&& cta_state_shapes(pre, members.len())
            &&& pre.pending_stores.len() == 0
            &&& pre.threads[t].pc < lines.len()
            &&& (out_dtype is F32 || out_dtype is Bf16)
            &&& members[t].target_arch == l.target_arch
            &&& spec_current_rd(pre.threads[t], addr_rd) == Ok(ga)
            &&& spec_current_f(pre.threads[t], val_f) == Ok(f_bits)
            &&& 0 <= f_bits < 4294967296 && Storage::F32.finite(f_bits)
            &&& pre.ideal_regs[t].get(val_f.id) == Some(ideal_c)
            &&& ideal_reg(
                pre.threads[t],
                IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                val_f,
            ) == Some(ideal_c)
            &&& ({
                let eb = element::width(out_dtype) as int;
                0 <= ga && ga + eb <= 18446744073709551616 && ga % eb == 0
            })
            &&& match out_dtype {
                Storage::F32 => lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                }),
                Storage::Bf16 => match lines[pre.threads[t].pc as int] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::StGlobalF32AsBf16 { addr_rd: a2, val_f: v2, tmp_h },
                    } => a2 == addr_rd && v2 == val_f && (tmp_h.id as int) < pre.threads[t].h.len()
                        && exists|b16: int| #[trigger]
                        cvt_rn_bf16_f32(l.target_arch, f_bits).allows(b16),
                    _ => false,
                },
                _ => false,
            }
            &&& wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                t,
                lines[pre.threads[t].pc as int]->Inst_inst,
            )
        }),
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let place = pctx.place();
            let lines = pctx.lines();
            let members = pctx.members();
            let (post, ev, stored_bits) = res;
            let th = pre.threads[t];
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post)
            &&& cta_state_shapes(post, members.len())
            &&& post.threads.len() == pre.threads.len() && post.events.len() == pre.events.len()
            &&& post.threads[t].pc == th.pc + 1
            &&& post.threads[t].r == th.r && post.threads[t].rd == th.rd && post.threads[t].p
                == th.p && post.threads[t].f == th.f && post.threads[t].h.len() == th.h.len()
            &&& (forall|u: int|
                0 <= u < members.len() && u != t ==> post.threads[u] == pre.threads[u]
                    && post.events[u] == pre.events[u])
            &&& post.events[t] == pre.events[t].push(ev)
            &&& post.ideal_regs == pre.ideal_regs
            &&& post.global_ideal == pre.global_ideal.insert(ga, ideal_c)
            &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
                && post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
                == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
                && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic && post.barriers == pre.barriers
                && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
                && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.vclock == pre.vclock && post.tma_acquired
                == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor && post.bar_epoch
                == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& ev.is_write && ev.addr == ga && ev.width == element::width(out_dtype)
            &&& valid_event_data(ev) && le_bytes_to_bits(ev.bytes) == stored_bits
            &&& match out_dtype {
                Storage::F32 => stored_bits == f_bits,
                Storage::Bf16 => cvt_rn_bf16_f32(l.target_arch, f_bits).allows(stored_bits),
                _ => false,
            }
        }),
{
    let l = &pctx.vc.l;
    let lines = pctx.lines();
    let members = pctx.members();
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let ctx = members[t];
    let inst = lines[th.pc as int]->Inst_inst;
    let step_idx = pre.events[t].len();
    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let next_iv = IdealValues {
        regs: pre.ideal_regs[t],
        words: pre.global_ideal.insert(ga, ideal_c),
    };
    assert(ideal_transfer(inst, th, pre_iv) == Some(next_iv));
    let (next_th, ev, stored_bits) = match out_dtype {
        Storage::F32 => {
            let next_th = spec_with_pc(
                ThreadState { mem: spec_store_u32_le(th.mem, ga, f_bits), ..th },
                th.pc + 1,
            );
            let ev = MemoryEvent {
                step_index: step_idx,
                pc: th.pc,
                is_write: true,
                addr: ga,
                width: 4,
                bytes: spec_u32_le_bytes(f_bits),
            };
            assert(spec_step(lines, ctx, th) == StepOutcome::Next(next_th));
            assert(spec_step_mem_event(lines, ctx, th, step_idx) == Some(ev));
            lemma_le_bytes_roundtrip(f_bits, false);
            (next_th, ev, f_bits)
        },
        Storage::Bf16 => {
            let tmp_h = match inst {
                KernelInst::StGlobalF32AsBf16 { tmp_h, .. } => tmp_h,
                _ => Reg16 { id: 0 },
            };
            let res_sc = cvt_rn_bf16_f32(l.target_arch, f_bits);
            let b0 = choose|b16: int| #[trigger] res_sc.allows(b16);
            assert(res_sc is Finite);
            let req = (ctx.scalar_choices)(th.scalar_ordinal);
            let h = match verikernel_model::operational::scalar::spec_resolve_scalar(res_sc, req) {
                Ok(v) => v,
                Err(_) => 0,
            };
            assert(verikernel_model::operational::scalar::spec_resolve_scalar(res_sc, req) == Ok(h)
                && res_sc.allows(h)) by {
                let codes = res_sc->Finite_0;
                assert(codes.contains(b0));
            }
            assert(0 <= h < 65536) by {
                assert(res_sc is Finite);
            }
            let lo = h % 256;
            let hi = h / 256;
            let next_th = spec_with_pc(
                ThreadState {
                    scalar_ordinal: th.scalar_ordinal + 1,
                    h: th.h.update(tmp_h.id as int, Some(h)),
                    mem: th.mem.insert(ga, lo).insert(ga + 1, hi),
                    ..th
                },
                th.pc + 1,
            );
            let ev = MemoryEvent {
                step_index: step_idx,
                pc: th.pc,
                is_write: true,
                addr: ga,
                width: 2,
                bytes: seq![lo, hi],
            };
            assert(spec_step(lines, ctx, th) == StepOutcome::Next(next_th));
            assert(spec_step_mem_event(lines, ctx, th, step_idx) == Some(ev));
            lemma_le_bytes_roundtrip(h, true);
            (next_th, ev, h)
        },
        _ => (
            th,
            MemoryEvent {
                step_index: 0,
                pc: 0,
                is_write: false,
                addr: 0,
                width: 0,
                bytes: Seq::empty(),
            },
            0,
        ),
    };
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        ideal_regs: pre.ideal_regs.update(t, next_iv.regs),
        events: pre.events.update(t, pre.events[t].push(ev)),
        global_ideal: next_iv.words,
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(inst_dst_r(inst) is None);
    (post, ev, stored_bits)
}

/// Surjection `0..n -> 0..n` on `OutStoreSite::acc_idx` is automatically injective.
proof fn lemma_store_sites_acc_injective(sites: Seq<OutStoreSite>, n: nat)
    requires
        n <= 64,
        sites.len() == n,
        forall|i: int| 0 <= i < n ==> ((#[trigger] sites[i]).acc_idx as nat) < n,
        forall|a: u32| (a as nat) < n ==> #[trigger] has_store_site(sites, a),
    ensures
        forall|i: int, j: int|
            0 <= i < n && 0 <= j < n && i != j ==> (#[trigger] sites[i]).acc_idx != (
            #[trigger] sites[j]).acc_idx,
{
    reveal(has_store_site);
    assert forall|i: int, j: int| 0 <= i < n && 0 <= j < n && i != j implies (
    #[trigger] sites[i]).acc_idx != (#[trigger] sites[j]).acc_idx by {
        if sites[i].acc_idx == sites[j].acc_idx {
            let full = vstd::set_lib::set_int_range(0, n as int);
            let idxs = full.remove(j);
            let img = idxs.map(|k: int| sites[k].acc_idx as int);
            vstd::set_lib::lemma_int_range(0, n as int);
            assert(full.len() == n);
            assert(idxs.len() == n - 1);
            vstd::set_lib::lemma_map_size_bound(idxs, img, |k: int| sites[k].acc_idx as int);
            assert(full.subset_of(img)) by {
                assert forall|a: int| full.contains(a) implies img.contains(a) by {
                    assert(has_store_site(sites, a as u32));
                    let k = choose|k: int|
                        0 <= k < sites.len() && (#[trigger] sites[k]).acc_idx == a as u32;
                    if k == j {
                        assert(idxs.contains(i) && sites[i].acc_idx as int == a);
                    } else {
                        assert(idxs.contains(k) && sites[k].acc_idx as int == a);
                    }
                }
            }
            vstd::set_lib::lemma_len_subset(full, img);
        }
    }
}

/// Distinct `(t, ai) != (u, a2)` within a CTA map to distinct global output coordinates.
proof fn lemma_acc_global_pos_ne(
    rl: RingLayout,
    kind: PipelineKind,
    ctx0: ThreadContext,
    t: int,
    ai: nat,
    u: int,
    a2: nat,
)
    requires
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => rl.num_threads == 128 && rl.tile_m == 64
                && rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => rl.num_threads == 32 && (m_panels
                == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
        },
        0 <= t < rl.num_threads as int && ai < kind.num_acc(),
        0 <= u < rl.num_threads as int && a2 < kind.num_acc(),
        t != u || ai != a2,
    ensures
        acc_global_pos(rl, kind, ctx0, u, a2) != acc_global_pos(rl, kind, ctx0, t, ai),
{
    let pos = acc_global_pos(rl, kind, ctx0, t, ai);
    let pos2 = acc_global_pos(rl, kind, ctx0, u, a2);
    let (r1, c1) = acc_local_coord(kind, t, ai);
    let (r2, c2) = acc_local_coord(kind, u, a2);
    lemma_local_coord_injective(kind, rl, t, ai);
    lemma_local_coord_injective(kind, rl, u, a2);
    if pos2 == pos {
        let r_idx = if rl.batch_dim is Some {
            1int
        } else {
            0int
        };
        assert(pos2[r_idx] == pos[r_idx] && pos2[r_idx + 1] == pos[r_idx + 1]);
        assert(r1 == r2 && c1 == c2);
        assert(local_coord_owner(kind, r1, c1) == (t, ai));
        assert(local_coord_owner(kind, r2, c2) == (u, a2));
    }
}

/// Update `pipe_stores_ok` after appending one epilogue store event for `(t, si)`.
proof fn lemma_store_stores_ok_post(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
    si: int,
    ev: MemoryEvent,
    stored_bits: int,
    ideal_c: Cut,
)
    requires
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let base = pctx.vc.base;
            let ctx0 = pctx.ctx0();
            let mem = pctx.vc.mem;
            let plan = &pctx.plan;
            &&& binding(s, l, inp, base, mem)
            &&& plan.rl.num_threads as nat == pre.events.len()
            &&& plan.rl.num_threads as nat == post.events.len()
            &&& plan.rl.num_threads as nat == g.store_done.len()
            &&& plan.rl.num_threads as nat == g.store_ev_idx.len()
            &&& match plan.kind {
                PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m
                    == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32
                    || n_dim == 64),
                PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32 && (
                m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                    && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels,
            }
            &&& 0 <= t < plan.rl.num_threads as int
            &&& 0 <= si < plan.kind.num_acc() as int
            &&& plan.rl.num_threads > 0 && plan.rl.stages >= 2
            &&& plan.store_sites@.len() == plan.kind.num_acc()
            &&& plan.store_sites@[si].acc_idx < plan.kind.num_acc()
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int && u != t ==> post.events[u] == pre.events[u])
            &&& post.events[t] == pre.events[t].push(ev)
            &&& ({
                let ai = plan.store_sites@[si].acc_idx as nat;
                let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
                let ga = cell_address(s, inp, base, plan.cs.out_buf, pos);
                let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                let out_d = plan.cs.out_dtype;
                let batch = cta_batch_prefix(plan.rl, ctx0);
                let (r_loc, c_loc) = acc_local_coord(plan.kind, t, ai);
                let row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
                let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
                let raw = contraction_exact_real(
                    inp,
                    plan.cs.lhs_buf as int,
                    plan.cs.rhs_buf as int,
                    batch,
                    row,
                    col,
                    plan.cs.k_dim.eval(inp) as nat,
                );
                &&& g2 == (PipeGhost {
                    store_done: g.store_done.update(t, g.store_done[t].insert(ai)),
                    store_ev_idx: g.store_ev_idx.update(
                        t,
                        g.store_ev_idx[t].insert(ai, pre.events[t].len() as int),
                    ),
                    ..g
                })
                &&& post.global_ideal == pre.global_ideal.insert(ga, ideal_c)
                &&& (out_d is Bf16 || out_d is F32)
                &&& buffer_dtype_at(s, plan.cs.out_buf as int) == out_d
                &&& cell(s, inp, plan.cs.out_buf, pos)
                &&& ev.is_write && ev.addr == ga && ev.width == element::width(out_d)
                &&& valid_event_data(ev) && le_bytes_to_bits(ev.bytes) == stored_bits
                &&& out_d.finite(stored_bits)
                &&& reference_finite_storable(out_d, ref_v)
                &&& ideal_c == plan.cs.epilogue.apply_cut(Cut::point(raw))
                &&& quantity::agrees(ref_v, Some(ideal_c))
                &&& match resolved_policy(s, plan.cs.out_buf as int) {
                    Some(pol) => value_within(&pol, out_d.decode(stored_bits), ref_v),
                    None => false,
                }
            })
            &&& pipe_stores_ok(s, inp, base, ctx0, plan, pre, g)
        }),
    ensures
        pipe_stores_ok(&pctx.vc.s, &pctx.vc.inp, pctx.vc.base, pctx.ctx0(), &pctx.plan, post, g2),
{
    hide(eval_expr);
    hide(contraction_exact_real);
    let s = &pctx.vc.s;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let ctx0 = pctx.ctx0();
    let mem = pctx.vc.mem;
    let plan = &pctx.plan;
    reveal(pipe_stores_ok);
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let out_buf = plan.cs.out_buf;
    let ai = plan.store_sites@[si].acc_idx as nat;
    let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
    let ga = cell_address(s, inp, base, out_buf, pos);
    assert forall|u: int, a2: nat|
        0 <= u < n && a2 < num_acc && #[trigger] g2.store_done[u].contains(a2) implies {
        let pos2 = acc_global_pos(plan.rl, plan.kind, ctx0, u, a2);
        let ga2 = cell_address(s, inp, base, out_buf, pos2);
        let batch = cta_batch_prefix(plan.rl, ctx0);
        let (r_loc, c_loc) = acc_local_coord(plan.kind, u, a2);
        let row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
        let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
        let raw_cut = Cut::point(
            contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                batch,
                row,
                col,
                plan.cs.k_dim.eval(inp) as nat,
            ),
        );
        let ideal_c2 = plan.cs.epilogue.apply_cut(raw_cut);
        let ref_v = eval_expr(s, inp, pos2, Seq::empty(), &s.math.outputs@[0].body);
        &&& g2.store_ev_idx[u].dom().contains(a2)
        &&& 0 <= g2.store_ev_idx[u][a2] < post.events[u].len()
        &&& {
            let e = post.events[u][g2.store_ev_idx[u][a2]];
            let bits = le_bytes_to_bits(e.bytes);
            &&& e.is_write && event_at(s, inp, base, e, out_buf, pos2) && valid_event_data(e)
            &&& plan.cs.out_dtype.finite(bits)
            &&& (!s.numerics.require_finite || reference_finite_storable(plan.cs.out_dtype, ref_v))
            &&& match resolved_policy(s, out_buf as int) {
                Some(pol) => value_within(&pol, plan.cs.out_dtype.decode(bits), ref_v),
                None => false,
            }
            &&& post.global_ideal.get(ga2) == Some(ideal_c2)
            &&& quantity::agrees(ref_v, Some(ideal_c2))
        }
    } by {
        if u == t && a2 == ai {
            assert(post.events[t][g2.store_ev_idx[t][ai]] == ev);
            assert(post.global_ideal.get(ga) == Some(ideal_c));
        } else {
            assert(g.store_done[u].contains(a2));
            let pos2 = acc_global_pos(plan.rl, plan.kind, ctx0, u, a2);
            let ga2 = cell_address(s, inp, base, out_buf, pos2);
            lemma_acc_global_pos_ne(plan.rl, plan.kind, ctx0, t, ai, u, a2);
            lemma_binding_cells_disjoint(s, l, inp, base, mem, out_buf, pos, out_buf, pos2);
            assert(element::width(plan.cs.out_dtype) >= 2);
            assert(ga2 != ga && post.global_ideal.get(ga2) == pre.global_ideal.get(ga2));
        }
    }
}

/// Update `pipe_events_list_ok`, `pipe_global_ideal_dom_ok`, and `pipe_store_tail_ok`.
proof fn lemma_store_events_post(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
    si: int,
    ev: MemoryEvent,
    ideal_c: Cut,
)
    requires
        ({
            let s = &pctx.vc.s;
            let inp = &pctx.vc.inp;
            let base = pctx.vc.base;
            let ctx0 = pctx.ctx0();
            let plan = &pctx.plan;
            &&& plan.rl.num_threads as nat == pre.threads.len()
            &&& plan.rl.num_threads as nat == post.threads.len()
            &&& plan.rl.num_threads as nat == pre.events.len()
            &&& plan.rl.num_threads as nat == post.events.len()
            &&& plan.rl.num_threads as nat == g.store_done.len()
            &&& plan.rl.num_threads as nat == g.store_ev_idx.len()
            &&& 0 <= t < plan.rl.num_threads as int
            &&& 0 <= si < plan.kind.num_acc() as int
            &&& plan.rl.num_threads > 0 && plan.rl.stages >= 2
            &&& plan.store_sites@.len() == plan.kind.num_acc()
            &&& store_sites_sorted(plan.store_sites@)
            &&& (forall|k: int|
                0 <= k < plan.kind.num_acc() as int && k != si ==> (
                #[trigger] plan.store_sites@[k]).acc_idx != plan.store_sites@[si].acc_idx)
            &&& plan.loop_exit_pc < plan.store_sites@[si].pc
            &&& plan.store_sites@[si].acc_idx < plan.kind.num_acc()
            &&& pre.threads[t].pc == plan.store_sites@[si].pc as nat
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int && u != t ==> post.threads[u] == pre.threads[u]
                    && post.events[u] == pre.events[u])
            &&& post.events[t] == pre.events[t].push(ev)
            &&& ({
                let ai = plan.store_sites@[si].acc_idx as nat;
                let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
                let ga = cell_address(s, inp, base, plan.cs.out_buf, pos);
                let out_d = plan.cs.out_dtype;
                &&& g2 == (PipeGhost {
                    store_done: g.store_done.update(t, g.store_done[t].insert(ai)),
                    store_ev_idx: g.store_ev_idx.update(
                        t,
                        g.store_ev_idx[t].insert(ai, pre.events[t].len() as int),
                    ),
                    ..g
                })
                &&& post.global_ideal == pre.global_ideal.insert(ga, ideal_c)
                &&& (out_d is Bf16 || out_d is F32)
                &&& buffer_dtype_at(s, plan.cs.out_buf as int) == out_d
                &&& cell(s, inp, plan.cs.out_buf, pos)
                &&& ev.is_write && ev.addr == ga && ev.width == element::width(out_d)
                &&& valid_event_data(ev)
            })
            &&& pipe_events_list_ok(s, inp, base, ctx0, plan, pre, g)
            &&& pipe_global_ideal_dom_ok(s, inp, base, ctx0, plan, pre, g)
            &&& pipe_store_tail_ok(plan, pre, g)
        }),
    ensures
        pipe_events_list_ok(
            &pctx.vc.s,
            &pctx.vc.inp,
            pctx.vc.base,
            pctx.ctx0(),
            &pctx.plan,
            post,
            g2,
        ),
        pipe_global_ideal_dom_ok(
            &pctx.vc.s,
            &pctx.vc.inp,
            pctx.vc.base,
            pctx.ctx0(),
            &pctx.plan,
            post,
            g2,
        ),
        pipe_store_tail_ok(&pctx.plan, post, g2),
{
    let s = &pctx.vc.s;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let ctx0 = pctx.ctx0();
    let plan = &pctx.plan;
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let out_buf = plan.cs.out_buf;
    let st = plan.store_sites@[si];
    let pc = st.pc;
    let ai = st.acc_idx as nat;
    let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
    let ga = cell_address(s, inp, base, out_buf, pos);
    reveal(store_sites_sorted);
    lemma_stores_before_step(plan.store_sites@, num_acc as int, pc as nat, Some(si));
    assert(!g.store_done[t].contains(ai)) by {
        reveal(pipe_store_tail_ok);
        let _ = pre.threads[t];
        let _ = plan.store_sites@[si];
    }
    assert(pipe_events_list_ok(s, inp, base, ctx0, plan, post, g2)) by {
        reveal(pipe_events_list_ok);
        assert forall|u: int, i: int| 0 <= u < n && 0 <= i < post.events[u].len() implies {
            let e = #[trigger] post.events[u][i];
            &&& valid_event_data(e)
            &&& if !e.is_write {
                exists|rb: u32, rp: Shape|
                    rb != out_buf && readable_buffer(s, rb as int) && event_at(
                        s,
                        inp,
                        base,
                        e,
                        rb,
                        rp,
                    )
            } else {
                exists|a2: nat|
                    a2 < num_acc && g2.store_done[u].contains(a2)
                        && g2.store_ev_idx[u].dom().contains(a2) && g2.store_ev_idx[u][a2] == i
                        && event_at(
                        s,
                        inp,
                        base,
                        e,
                        out_buf,
                        acc_global_pos(plan.rl, plan.kind, ctx0, u, a2),
                    )
            }
        } by {
            if u == t && i == pre.events[t].len() as int {
                assert(post.events[t][i] == ev && g2.store_done[t].contains(ai)
                    && g2.store_ev_idx[t][ai] == i && event_at(s, inp, base, ev, out_buf, pos));
            } else {
                let e = pre.events[u][i];
                assert(post.events[u][i] == e);
                if e.is_write {
                    let a2 = choose|a2: nat|
                        a2 < num_acc && g.store_done[u].contains(a2)
                            && g.store_ev_idx[u].dom().contains(a2) && g.store_ev_idx[u][a2] == i
                            && event_at(
                            s,
                            inp,
                            base,
                            e,
                            out_buf,
                            acc_global_pos(plan.rl, plan.kind, ctx0, u, a2),
                        );
                    assert(u == t ==> a2 != ai);
                    assert(g2.store_done[u].contains(a2) && g2.store_ev_idx[u][a2] == i);
                }
            }
        }
    }
    assert(pipe_global_ideal_dom_ok(s, inp, base, ctx0, plan, post, g2)) by {
        reveal(pipe_global_ideal_dom_ok);
        assert forall|a: int| #[trigger] post.global_ideal.dom().contains(a) implies exists|
            u: int,
            a2: nat,
        |
            0 <= u < n && a2 < num_acc && g2.store_done[u].contains(a2) && a == cell_address(
                s,
                inp,
                base,
                out_buf,
                acc_global_pos(plan.rl, plan.kind, ctx0, u, a2),
            ) by {
            if a == ga {
                assert(0 <= t < n && ai < num_acc && g2.store_done[t].contains(ai));
            } else {
                assert(pre.global_ideal.dom().contains(a));
                let (u, a2) = choose|u: int, a2: nat|
                    0 <= u < n && a2 < num_acc && g.store_done[u].contains(a2) && a == cell_address(
                        s,
                        inp,
                        base,
                        out_buf,
                        acc_global_pos(plan.rl, plan.kind, ctx0, u, a2),
                    );
                assert(g2.store_done[u].contains(a2));
            }
        }
    }
    assert(pipe_store_tail_ok(plan, post, g2)) by {
        reveal(pipe_store_tail_ok);
        assert forall|u: int| 0 <= u < n implies {
            let pcu = (#[trigger] post.threads[u]).pc;
            if pcu <= plan.loop_exit_pc {
                g2.store_done[u] == Set::<nat>::empty()
            } else {
                &&& (forall|k: int|
                    0 <= k < num_acc ==> (g2.store_done[u].contains(
                        plan.store_sites@[k].acc_idx as nat,
                    ) <==> (#[trigger] plan.store_sites@[k]).pc < pcu))
                &&& (forall|k: int|
                    0 <= k < num_acc && (#[trigger] plan.store_sites@[k]).pc < pcu
                        ==> g2.store_ev_idx[u][plan.store_sites@[k].acc_idx as nat] == (
                    post.events[u].len() as int) - stores_before(
                        plan.store_sites@,
                        num_acc as int,
                        pcu,
                    ) + k)
            }
        } by {
            let _ = pre.threads[u];
            if u == t {
                assert forall|k: int| 0 <= k < num_acc implies (g2.store_done[t].contains(
                    plan.store_sites@[k].acc_idx as nat,
                ) <==> (#[trigger] plan.store_sites@[k]).pc < pc + 1) by {
                    if k != si {
                        assert(plan.store_sites@[k].acc_idx != st.acc_idx);
                    }
                }
                assert forall|k: int|
                    0 <= k < num_acc && (#[trigger] plan.store_sites@[k]).pc < pc
                        + 1 implies g2.store_ev_idx[t][plan.store_sites@[k].acc_idx as nat] == (
                post.events[t].len() as int) - (si + 1) + k by {
                    if k != si {
                        assert(plan.store_sites@[k].acc_idx != st.acc_idx);
                        assert(plan.store_sites@[k].pc < pc);
                    }
                }
            }
        }
    }
}

/// Update `pipe_ghost_ok` and `pipe_phase1_ok` after one epilogue store step.
proof fn lemma_store_ghost_phase1_post(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
    si: int,
)
    requires
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let place = pctx.place();
            let lines = pctx.lines();
            let members = pctx.members();
            let mem = pctx.vc.mem;
            let plan = &pctx.plan;
            let num_iters = pctx.num_iters();
            &&& 0 <= t < plan.rl.num_threads as int
            &&& 0 <= si < plan.kind.num_acc() as int
            &&& plan.rl.num_threads > 0 && plan.rl.stages >= 2
            &&& plan.store_sites@.len() == plan.kind.num_acc()
            &&& plan.sym_at@.len() == lines.len()
            &&& plan.barsync_pc < plan.loop_hdr_pc && plan.loop_br_pc == plan.loop_hdr_pc + 2
                && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
                && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1
                < plan.wait_full_pc && plan.wait_full_pc + 1 < plan.arrive_empty_pc
                && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc
                == plan.loop_back_pc + 1
            &&& plan.loop_exit_pc < plan.store_sites@[si].pc < plan.ret_pc
            &&& plan.ret_pc + 1 == lines.len()
            &&& sym_subsumes(
                plan.sym_at@[plan.store_sites@[si].pc as int],
                plan.sym_at@[(plan.store_sites@[si].pc + 1) as int],
            )
            &&& g.phase == 1
            &&& cta_state_shapes(post, plan.rl.num_threads as nat)
            &&& pre.threads[t].pc == plan.store_sites@[si].pc as nat
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& post.threads[t].r == pre.threads[t].r && post.threads[t].rd == pre.threads[t].rd
                && post.threads[t].p == pre.threads[t].p && post.threads[t].f == pre.threads[t].f
                && post.threads[t].h.len() == pre.threads[t].h.len()
            &&& post.threads.len() == pre.threads.len() && post.events.len() == pre.events.len()
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int && u != t ==> post.threads[u] == pre.threads[u]
                    && post.events[u] == pre.events[u])
            &&& post.ideal_regs == pre.ideal_regs
            &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
                && post.pending_wgmmas == pre.pending_wgmmas
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
                == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
                && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic && post.barriers == pre.barriers
                && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
                && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.vclock == pre.vclock && post.tma_acquired
                == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor && post.bar_epoch
                == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& g2.phase == g.phase && g2.k_col == g.k_col && g2.ta == g.ta && g2.rem_arrive
                == g.rem_arrive && g2.col_end_vc == g.col_end_vc && g2.t_iter == g.t_iter
                && g2.t_arrived == g.t_arrived && g2.acc_words == g.acc_words && g2.acc_ideals
                == g.acc_ideals && g2.acc_steps == g.acc_steps && g2.init_full == g.init_full
                && g2.init_empty == g.init_empty && g2.init_fenced == g.init_fenced
                && g2.store_done.len() == g.store_done.len() && g2.store_ev_idx.len()
                == g.store_ev_idx.len()
            &&& pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, pre, g)
            &&& pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, pre, g)
        }),
    ensures
        pipe_ghost_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.members(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            post,
            g2,
        ),
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            post,
            g2,
        ),
{
    let s = &pctx.vc.s;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let place = pctx.place();
    let lines = pctx.lines();
    let members = pctx.members();
    let mem = pctx.vc.mem;
    let plan = &pctx.plan;
    let num_iters = pctx.num_iters();
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let pc = plan.store_sites@[si].pc;
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            let ecu = thread_eval_ctx(l, inp, plan, g, u);
            assert(thread_eval_ctx(l, inp, plan, g2, u) == ecu);
            assert forall|a2: int| 0 <= a2 < num_acc implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g2,
                u,
                a2,
            ) by {
                assert(acc_elem_ok(plan, inp, members[0], g, u, a2));
            }
            let pre_ivu = IdealValues { regs: pre.ideal_regs[u], words: pre.global_ideal };
            let post_ivu = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
            lemma_agrees_frame_mem_h_words(
                plan.sym_at@[pre.threads[u].pc as int],
                s,
                l,
                inp,
                place,
                members[u],
                ecu,
                pre.threads[u],
                post.threads[u],
                pre_ivu,
                post_ivu,
            );
            if u == t {
                lemma_sym_subsumes_agrees(
                    plan.sym_at@[pc as int],
                    plan.sym_at@[(pc + 1) as int],
                    s,
                    l,
                    inp,
                    place,
                    members[t],
                    ecu,
                    post.threads[t],
                    post_ivu,
                );
            }
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
        let _ = pre.threads[0];
        if t == 0 {
            assert(g.k_col == num_iters);
        }
        lemma_ring_inv_frame(
            s,
            l,
            inp,
            place,
            members[0],
            mem,
            plan.rl,
            num_iters,
            g2.k_col,
            g2.ta,
            g2.rem_arrive,
            g2.col_end_vc,
            pre,
            post,
        );
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
        }
    }
}

/// Epilogue global output store step at `plan.store_sites@[si]` preserving `pipe_common_inv`.
pub proof fn lemma_pipe_step_store(
    pctx: PipelineStepCtx,
    pre: CtaState,
    g: PipeGhost,
    t: int,
    si: int,
) -> (res: (CtaState, PipeGhost))
    requires
        pctx.valid_env(),
        0 <= t < pctx.plan.rl.num_threads as int,
        0 <= si < pctx.plan.kind.num_acc() as int,
        pctx.common_inv(pre, g),
        pre.threads[t].pc == pctx.plan.store_sites@[si].pc as nat,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            pctx.lines()[pctx.plan.store_sites@[si].pc as int]->Inst_inst,
        ),
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let plan = &pctx.plan;
            let (post, g2) = res;
            let lines = pctx.lines();
            let members = pctx.members();
            let place = pctx.place();
            let ai = plan.store_sites@[si].acc_idx as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int && u != t ==> post.threads[u] == pre.threads[u])
            &&& post.pending_loads == pre.pending_loads
            &&& pctx.common_inv(post, g2)
            &&& g2 == (PipeGhost {
                store_done: g.store_done.update(t, g.store_done[t].insert(ai)),
                store_ev_idx: g.store_ev_idx.update(
                    t,
                    g.store_ev_idx[t].insert(ai, pre.events[t].len() as int),
                ),
                ..g
            })
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    lemma_pipeline_ctx_elim(pctx);
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let mem = pctx.vc.mem;
    let choices = pctx.vc.choices;
    let svc = pctx.vc.svc;
    let plan = &pctx.plan;
    let c = pctx.c;
    let lines = pctx.lines();
    let members = pctx.members();
    let place = pctx.place();
    let num_iters = pctx.num_iters();
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let k_steps = plan.kind.k_steps();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    let st = plan.store_sites@[si];
    let pc = st.pc;
    let ai = st.acc_idx as nat;
    let pos = acc_global_pos(plan.rl, plan.kind, members[0], t, ai);
    let out_buf = plan.cs.out_buf;
    let ga = cell_address(s, inp, base, out_buf, pos);
    assert(plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s) && input_valid(s, inp) && num_iters
        >= 1 && plan.rl.tile_k as nat == 16nat * k_steps && k_steps >= 1 && buffer_dtype_at(
        s,
        out_buf as int,
    ) == plan.cs.out_dtype && resolved_policy(s, out_buf as int) == Some(
        TolerancePolicy::Bounded {
            abs_tol: plan.cs.abs_tol,
            rel_tol: plan.cs.rel_tol,
            scale: plan.cs.scale,
        },
    )) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        let inp_v = *inp;
        assert(input_valid(s, &inp_v));
        let kv = plan.cs.k_dim.eval(&inp_v);
        let tk = plan.rl.tile_k as int;
        assert(kv >= tk && tk > 0);
        lemma_div_is_ordered(tk, kv, tk);
        lemma_div_by_self(tk);
        assert(kv / tk >= 1);
    }
    assert(num_acc <= 64) by {
        reveal(PipelinePlan::compute_valid);
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { n_dim, .. }, ComputeSites::Wgmma { .. }) => {
                assert(n_dim <= 64 && num_acc == (n_dim / 2) as nat);
            },
            (PipelineKind::MmaSync { m_panels, n_panels, .. }, ComputeSites::Mma { .. }) => {
                assert(m_panels <= 2 && n_panels <= 4 && num_acc == 4nat * (m_panels as nat) * (
                n_panels as nat));
            },
            _ => assert(false),
        }
    }
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_br_pc == plan.loop_hdr_pc + 2
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < pc && pc < plan.ret_pc
        && plan.sym_at@.len() == lines.len() && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == num_acc && ai < num_acc && store_sites_sorted(
        plan.store_sites@,
    ) && (forall|k: int|
        0 <= k < num_acc as int && k != si ==> (#[trigger] plan.store_sites@[k]).acc_idx
            != plan.store_sites@[si].acc_idx) && sym_subsumes(
        plan.sym_at@[pc as int],
        plan.sym_at@[(pc + 1) as int],
    ) && (st.val_f.id as int) < plan.sym_at@[pc as int].f@.len()
        && plan.sym_at@[pc as int].f@[st.val_f.id as int] == (match plan.env.scale_bits {
        None => SymF32::Acc(st.acc_idx),
        Some(sb) => SymF32::ScaledAcc { idx: st.acc_idx, factor_bits: sb },
    }) && match plan.cs.out_dtype {
        Storage::F32 => lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd: st.addr_rd, val_f: st.val_f },
        }),
        Storage::Bf16 => match lines[pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. },
            } => addr_rd == st.addr_rd && val_f == st.val_f,
            _ => false,
        },
        _ => false,
    }) by {
        reveal(PipelinePlan::sites_valid);
        let _ = plan.store_sites@[si];
        lemma_store_sites_acc_injective(plan.store_sites@, num_acc);
    }
    let ect = thread_eval_ctx(l, inp, plan, g, t);
    let ivt = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    assert(g.phase == 1 && cta_state_shapes(pre, n) && g.store_done.len() == n
        && g.store_ev_idx.len() == n && g.acc_words.len() == n && g.acc_words[t].len() == num_acc
        && g.acc_ideals.len() == n && g.acc_ideals[t].len() == num_acc && g.acc_steps.len() == n
        && g.acc_steps[t].len() == num_acc && g.acc_steps[t][ai as int] == num_iters * k_steps
        && acc_elem_ok(plan, inp, members[0], g, t, ai as int) && plan.sym_at@[pc as int].agrees(
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        pre.threads[t],
        ivt,
    ) && match lines[pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. } } => (tmp_h.id as int)
            < pre.threads[t].h.len(),
        _ => true,
    }) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
        let _ = plan.store_sites@[si];
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
    }
    assert(g.acc_steps[t][ai as int] >= 1) by (nonlinear_arith)
        requires
            num_iters >= 1 && k_steps >= 1,
            g.acc_steps[t][ai as int] == num_iters * k_steps,
    ;
    assert(ect.acc_has_override[ai as int]);
    lemma_store_addr_eq(pctx, t, si, ect);
    lemma_agrees_rd(
        &plan.sym_at@[pc as int],
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        pre.threads[t],
        ivt,
        st.addr_rd,
        ga,
    );
    let exp_f = plan.sym_at@[pc as int].f@[st.val_f.id as int];
    let (f_bits, f_cut) = eval_sym_f32(ect, exp_f)->Some_0;
    assert(eval_sym_f32(ect, exp_f) == Some((f_bits, f_cut)) && sym_f32_needs_override(ect, exp_f));
    lemma_agrees_f(
        &plan.sym_at@[pc as int],
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        pre.threads[t],
        ivt,
        st.val_f,
        f_bits,
        f_cut,
    );
    lemma_store_value_ok(s, l, inp, members[0], plan, g, t, st.acc_idx, num_iters, f_bits, f_cut);
    assert(pre.pending_stores.len() == 0) by {
        reveal(pipe_ghost_ok);
    };
    let (post, ev, stored_bits) = lemma_store_step_exec(
        pctx,
        pre,
        t,
        plan.cs.out_dtype,
        st.addr_rd,
        st.val_f,
        ga,
        f_bits,
        f_cut,
    );
    let g2 = PipeGhost {
        store_done: g.store_done.update(t, g.store_done[t].insert(ai)),
        store_ev_idx: g.store_ev_idx.update(
            t,
            g.store_ev_idx[t].insert(ai, pre.events[t].len() as int),
        ),
        ..g
    };
    lemma_store_ghost_phase1_post(pctx, pre, post, g, g2, t, si);
    lemma_store_stores_ok_post(pctx, pre, post, g, g2, t, si, ev, stored_bits, f_cut);
    lemma_store_events_post(pctx, pre, post, g, g2, t, si, ev, f_cut);
    (post, g2)
}

} // verus!
