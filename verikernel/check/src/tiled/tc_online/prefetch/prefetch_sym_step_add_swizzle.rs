//! Bounds and symbolic addition for swizzled shared-memory addresses.
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

proof fn lemma_xor128b_row_bound(lin: int)
    requires
        0 <= lin,
    ensures
        0 <= tma_swizzle_addr(lin, SwizzleKind::Xor128B) < ((lin / 128) + 1) * 128,
{
    reveal_with_fuel(xor_bits, 4);
    assert(0 <= xor_bits((lin / 16) % 8, (lin / 128) % 8, 3) < 8);
}

pub proof fn lemma_pf_swz_addr_bound(
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    ec: PfEvalCtx,
    env: PfSymEnv,
    val: PfSymU32,
)
    requires
        val matches PfSymU32::SwzAddr {
            region,
            slot_kind,
            stride,
            off,
            row_mode,
            row_extra,
            col_off,
        } && region == env.arena_region && row_extra <= 128 && col_off <= 96 && ((slot_kind == 0
            && (off as int) + 8192 <= (env.epi_off as int) + (env.n_blks as int) * 8192 && row_mode
            == 1 && row_extra == 0) || (slot_kind != 0 && stride == env.slot_stride && (off as int)
            + 4096 <= (env.slot_stride as int) && row_mode == 0 && row_extra <= 16)),
        ec.stages == env.stages && 2 <= env.stages <= 16,
        0 <= ctx.coords.tid_x < env.num_threads && ctx.coords.lane_id == ctx.coords.tid_x % 32,
        env.num_threads == 128 || env.num_threads == 32,
        match placement::general_binding(l, place, env.arena_region) {
            Some(rg) => (rg.base as int) + (rg.bytes as int) <= 4294967296 && (rg.bytes as int) >= (
            env.stages as int) * (env.slot_stride as int) && (rg.bytes as int) >= (
            env.epi_off as int) + (env.n_blks as int) * 8192,
            None => false,
        },
    ensures
        pf_eval_u32(l, place, ctx, ec, val) is Some,
        0 <= pf_eval_u32(l, place, ctx, ec, val)->Some_0 < 4294967296,
{
    if let PfSymU32::SwzAddr { region, slot_kind, stride, off, row_mode, row_extra, col_off } =
        val {
        let lin = pf_swz_lin_val(ctx, row_mode, row_extra, col_off);
        let slot = pf_eval_slot(slot_kind, ec.stages, ec.iter);
        if slot_kind != 0 {
            assert(slot * (stride as int) + (off as int) + 4096 <= (ec.stages as int) * (
            stride as int)) by (nonlinear_arith)
                requires
                    0 <= slot < ec.stages as int,
                    (off as int) + 4096 <= stride as int,
            ;
        }
        lemma_xor128b_row_bound(lin);
        assert(lin / 128 < if row_mode == 1 {
            64int
        } else {
            32int
        });
    }
}

pub(super) fn pf_step_add_swz(
    st: &PfSymFile,
    dst_r: Reg32,
    lhs_r: Reg32,
    rr: Reg32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg: rr } },
            },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() || (rr.id as usize)
        >= st.r.len() || env.stages > 16 || env.slot_stride > 1048576 || env.epi_off > 1048576
        || env.n_blks > 16 {
        return None;
    }
    let val = match (st.r[lhs_r.id as usize], st.r[rr.id as usize]) {
        (
            PfSymU32::SmemAddr { region, slot_kind, stride, off },
            PfSymU32::SwzOff { row_mode, row_extra, col_off },
        ) if region == env.arena_region && row_extra <= 128 && col_off <= 96 && ((slot_kind == 0
            && (off as u64) + 8192 <= (env.epi_off as u64) + (env.n_blks as u64) * 8192 && row_mode
            == 1 && row_extra == 0) || (slot_kind != 0 && stride == env.slot_stride && (off as u64)
            + 4096 <= (env.slot_stride as u64) && row_mode == 0 && row_extra <= 16)) => {
            PfSymU32::SwzAddr { region, slot_kind, stride, off, row_mode, row_extra, col_off }
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg: rr } };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, lhs_r);
            lemma_pf_agrees_r(st, ac, th, iv, rr);
            lemma_pf_swz_addr_bound(l, place, ctx, ec, *env, val);
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

} // verus!
