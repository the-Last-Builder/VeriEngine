//! Equality of the ideal sum of products and the row dot product.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::error_s1::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::ring::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Prefix `quantity::sum_cuts` of `s1_prod_cut(q, k)` equals `Cut::point(tc_flat_dot_real(...))`.
pub proof fn lemma_hopper_sum_cuts_eq_row_dot(
    ctx: TcCtaCtx,
    i: int,
    j: int,
    q: Seq<u16>,
    k: Seq<u16>,
    len: nat,
)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().seq_len as int && 0 <= j < ctx.geo().seq_len as int,
        len <= ctx.geo().feat_dim as nat && q.len() >= len && k.len() >= len,
        forall|d: int|
            #![trigger q[d]]
            #![trigger k[d]]
            0 <= d < len as int ==> q[d] == ctx.q_half(i, d) && k[d] == ctx.k_half(j, d),
    ensures
        ({
            let sp = ctx.sp();
            let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
            let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
            let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * (sp.seq_len as int)
                + i;
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * (
            sp.seq_len as int) + j;
            quantity::sum_cuts(len, s1_prod_cut(q, k)) == Cut::point(
                tc_flat_dot_real(
                    &ctx.inp,
                    sp.q_buf as int,
                    sp.k_buf as int,
                    q_sh,
                    k_sh,
                    q_row,
                    k_row,
                    sp.feat_dim as int,
                    len,
                ),
            )
        }),
    decreases len,
{
    assert(ctx.geo().seq_len == ctx.sp().seq_len && ctx.geo().feat_dim == ctx.sp().feat_dim) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    if len > 0 {
        let lm1 = (len - 1) as nat;
        lemma_hopper_sum_cuts_eq_row_dot(ctx, i, j, q, k, lm1);
        let d = lm1 as int;
        lemma_qkv_half_valid(ctx, i, j, d);
        let qv = Storage::Bf16.decode(q[d] as int);
        let kv = Storage::Bf16.decode(k[d] as int);
        lemma_mul_points(qv, kv);
        let sp = ctx.sp();
        let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
        let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
        let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * (sp.seq_len as int)
            + i;
        let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * (sp.seq_len as int)
            + j;
        let prev = tc_flat_dot_real(
            &ctx.inp,
            sp.q_buf as int,
            sp.k_buf as int,
            q_sh,
            k_sh,
            q_row,
            k_row,
            sp.feat_dim as int,
            lm1,
        );
        lemma_add_points(prev, qv * kv);
    }
}

} // verus!
