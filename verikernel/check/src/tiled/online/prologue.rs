//! O(1) soundness proof for the straight-line prologue abstract interpreter,
//! threaded through `OnlineStepCtx` and opaque `online_trace_at`.
use super::dot_match::*;
pub use super::prologue_sym::*;
use super::steps::*;
use super::steps_mem::*;
use crate::tiled::ctx::*;
use verikernel_model::effects::element;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn state_matches_sym(
    view: ThreadMemView,
    layout: GridLayout,
    ctx: ThreadContext,
    st: ThreadState,
    r: Seq<SymU32>,
    rd: Seq<SymU64>,
) -> bool {
    &&& st.r.len() == r.len() && st.rd.len() == rd.len()
    &&& forall|id: int|
        0 <= id < r.len() && #[trigger] r[id] != SymU32::Unknown ==> st.r[id] == Some(
            r[id].eval(view, layout, ctx),
        )
    &&& forall|id: int|
        0 <= id < rd.len() && #[trigger] rd[id] != SymU64::Unknown ==> st.rd[id] == Some(
            rd[id].eval(view, layout, ctx),
        )
}

proof fn lemma_prologue_step_wide(
    oc: OnlineStepCtx,
    env: PrologueEnv,
    tr: OnlineTraceAt,
    r0: Seq<SymU32>,
    rd0: Seq<SymU64>,
    r1: Seq<SymU32>,
    rd1: Seq<SymU64>,
) -> (tr2: OnlineTraceAt)
    requires
        oc.view.valid(),
        env.matches_view(oc.view, oc.ctx),
        oc.trace_at(tr),
        tr.k == tr.st.pc,
        tr.st.pc < oc.lines.len(),
        oc.lines[tr.st.pc as int] is Inst,
        oc.lines[tr.st.pc as int]->Inst_inst is MadLoU32
            || oc.lines[tr.st.pc as int]->Inst_inst is MulWideU32
            || oc.lines[tr.st.pc as int]->Inst_inst is AddU64,
        sym_step_spec(env, oc.lines[tr.st.pc as int]->Inst_inst, r0, rd0) == Some((r1, rd1)),
        tr.st.mem == oc.view.mem,
        tr.iv == empty_ideal(),
        tr.ev == Seq::<MemoryEvent>::empty(),
        state_matches_sym(oc.view, env.layout, oc.ctx, tr.st, r0, rd0),
    ensures
        oc.trace_at(tr2),
        tr2.k == tr.k + 1 && tr2.st.pc == tr.st.pc + 1,
        tr2.iv == empty_ideal() && tr2.ev == Seq::<MemoryEvent>::empty(),
        tr2.st.mem == oc.view.mem && tr2.st.h == tr.st.h && tr2.st.f == tr.st.f && tr2.st.p
            == tr.st.p,
        state_matches_sym(oc.view, env.layout, oc.ctx, tr2.st, r1, rd1),
{
    let view = oc.view;
    let ctx = oc.ctx;
    let ec = oc.exec();
    let pre = tr.st;
    let pc = pre.pc;
    assert(view.batch_prod > 0 && view.heads > 0 && view.kv_heads > 0 && view.per_group > 0
        && view.heads == view.kv_heads * view.per_group && 0 < view.seq_len <= 65536
        && view.batch_prod * view.heads * view.seq_len <= 16_777_216 && 0 <= view.q_base
        && view.q_base + 2 * (view.q_elems() as int) <= 18446744073709551616 && 0 <= view.out_base
        && view.out_base + (element::width(view.out_dtype) as int) * (view.q_elems() as int)
        <= 18446744073709551616 && (view.out_dtype is Bf16 || view.out_dtype is F32)) by {
        reveal(ThreadMemView::valid);
    }
    let inst = oc.lines[pc as int]->Inst_inst;
    let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctx);
    assert(0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
        < view.seq_len as int && 0 <= comp < 128) by {
        match env.layout {
            GridLayout::Interleaved1D { .. } => {
                lemma_mod_bound(ctx.coords.cta_x as int, view.heads as int);
                lemma_fundamental_div_mod(ctx.coords.cta_x as int, view.heads as int);
                assert(0 <= (ctx.coords.cta_x as int) / (view.heads as int) < view.seq_len as int)
                    by (nonlinear_arith)
                    requires
                        0 <= ctx.coords.cta_x < (view.heads * view.seq_len) as int,
                        view.heads > 0,
                        ctx.coords.cta_x as int == (view.heads as int) * ((ctx.coords.cta_x as int)
                            / (view.heads as int)) + (ctx.coords.cta_x as int) % (
                        view.heads as int),
                        0 <= (ctx.coords.cta_x as int) % (view.heads as int) < view.heads as int,
                ;
            },
            GridLayout::Factored3D { .. } => {},
        }
    }
    let g = h / (view.per_group as int);
    assert(0 <= g < view.kv_heads as int) by {
        lemma_fundamental_div_mod(h, view.per_group as int);
        lemma_mod_bound(h, view.per_group as int);
        assert(0 <= g < view.kv_heads as int) by (nonlinear_arith)
            requires
                0 <= h < view.heads as int,
                view.heads == view.kv_heads * view.per_group,
                view.per_group > 0,
                h == (view.per_group as int) * g + h % (view.per_group as int),
                0 <= h % (view.per_group as int) < view.per_group as int,
        ;
    }
    let bh = b * (view.heads as int) + h;
    let kvh = b * (view.kv_heads as int) + g;
    let q_row = bh * (view.seq_len as int) + i;
    assert(0 <= bh < (view.batch_prod * view.heads) as int && bh < 16_777_216 && 0 <= kvh < (
    view.batch_prod * view.kv_heads) as int && kvh < 16_777_216 && 0 <= q_row < (view.batch_prod
        * view.heads * view.seq_len) as int && q_row < 16_777_216) by (nonlinear_arith)
        requires
            0 <= b < view.batch_prod as int,
            0 <= h < view.heads as int,
            0 <= g < view.kv_heads as int,
            0 <= i < view.seq_len as int,
            view.heads == view.kv_heads * view.per_group,
            view.per_group > 0,
            view.seq_len > 0,
            view.batch_prod * view.heads * view.seq_len <= 16_777_216,
            bh == b * (view.heads as int) + h,
            kvh == b * (view.kv_heads as int) + g,
            q_row == bh * (view.seq_len as int) + i,
    ;
    match inst {
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            let av = r0[a_r.id as int].eval(view, env.layout, ctx);
            let cv = r0[c_r.id as int].eval(view, env.layout, ctx);
            let bv = match b_u32 {
                U32Operand::Imm { val } => val as int,
                U32Operand::Reg { reg } => r0[reg.id as int].eval(view, env.layout, ctx),
            };
            if env.per_group == 1 {
                lemma_div_basics(h);
                assert(g == h);
            }
            if env.batch_is_one {
                assert(b == 0 && bh == h);
            }
            assert(0 <= av * bv + cv < 4294967296) by (nonlinear_arith)
                requires
                    0 <= bh < 16_777_216,
                    0 <= kvh < 16_777_216,
                    0 <= q_row < 16_777_216,
                    av * bv + cv == bh || av * bv + cv == kvh || av * bv + cv == q_row,
            ;
            lemma_step_mad_lo_u32(ec, tr, dst_r, a_r, b_u32, c_r, av, bv, cv)
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let lv = r0[lhs_r.id as int].eval(view, env.layout, ctx);
            lemma_step_mul_wide(ec, tr, dst_rd, lhs_r, val, lv)
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let ls = rd0[lhs_rd.id as int];
            let rs = rd0[rhs_rd.id as int];
            let lv = ls.eval(view, env.layout, ctx);
            let rv = rs.eval(view, env.layout, ctx);
            let out_w = element::width(view.out_dtype) as int;
            assert(out_w == (if view.out_dtype is Bf16 {
                2int
            } else {
                4int
            }));
            assert((dst_rd.id as int) < rd0.len() && (lhs_rd.id as int) < rd0.len() && (
            rhs_rd.id as int) < rd0.len());
            assert(sym_rd_get(rd0, lhs_rd.id) == ls && sym_rd_get(rd0, rhs_rd.id) == rs);
            assert(env.out_dtype == view.out_dtype);
            assert(rd1 == rd0.update(dst_rd.id as int, rd1[dst_rd.id as int]) && r1 == r0);
            let out_s = rd1[dst_rd.id as int];
            assert(out_s.eval(view, env.layout, ctx) == lv + rv && (lv + rv == view.q_base + 2 * (
            q_row * 128) || lv + rv == view.out_base + out_w * (q_row * 128) || lv + rv
                == view.out_base + out_w * (q_row * 128 + comp))) by {
                if (ls == SymU64::QPtr && rs == SymU64::RowBytes256) || (rs == SymU64::QPtr && ls
                    == SymU64::RowBytes256) {
                    assert(out_s == SymU64::QRowPtr);
                    assert(lv + rv == view.q_base + 2 * (q_row * 128));
                } else if view.out_dtype is Bf16 && ((ls == SymU64::OutPtr && rs
                    == SymU64::RowBytes256) || (rs == SymU64::OutPtr && ls
                    == SymU64::RowBytes256)) {
                    assert(out_s == SymU64::OutRowPtr && out_w == 2);
                    assert(lv + rv == view.out_base + 2 * (q_row * 128));
                } else if view.out_dtype is F32 && ((ls == SymU64::OutPtr && rs
                    == SymU64::RowBytes512) || (rs == SymU64::OutPtr && ls
                    == SymU64::RowBytes512)) {
                    assert(out_s == SymU64::OutRowPtr && out_w == 4);
                    assert(lv + rv == view.out_base + 4 * (q_row * 128));
                } else if view.out_dtype is Bf16 && ((ls == SymU64::OutRowPtr && rs
                    == SymU64::CompBytes2) || (rs == SymU64::OutRowPtr && ls
                    == SymU64::CompBytes2)) {
                    assert(out_s == SymU64::OutElemPtr && out_w == 2);
                    assert(lv + rv == view.out_base + 2 * (q_row * 128 + comp));
                } else {
                    assert(view.out_dtype is F32 && ((ls == SymU64::OutRowPtr && rs
                        == SymU64::CompBytes4) || (rs == SymU64::OutRowPtr && ls
                        == SymU64::CompBytes4)));
                    assert(out_s == SymU64::OutElemPtr && out_w == 4);
                    assert(lv + rv == view.out_base + 4 * (q_row * 128 + comp));
                }
            }
            assert(0 <= lv + rv < 18446744073709551616) by (nonlinear_arith)
                requires
                    0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
                    0 <= comp < 128,
                    view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
                    0 <= view.q_base && view.q_base + 2 * (view.q_elems() as int)
                        <= 18446744073709551616,
                    0 <= view.out_base && view.out_base + out_w * (view.q_elems() as int)
                        <= 18446744073709551616,
                    out_w == 2 || out_w == 4,
                    lv + rv == view.q_base + 2 * (q_row * 128) || lv + rv == view.out_base + out_w
                        * (q_row * 128) || lv + rv == view.out_base + out_w * (q_row * 128 + comp),
            ;
            lemma_step_add_u64(ec, tr, dst_rd, lhs_rd, rhs_rd, lv, rv)
        },
        _ => tr,
    }
}

proof fn lemma_prologue_step(
    oc: OnlineStepCtx,
    env: PrologueEnv,
    tr: OnlineTraceAt,
    r0: Seq<SymU32>,
    rd0: Seq<SymU64>,
    r1: Seq<SymU32>,
    rd1: Seq<SymU64>,
) -> (tr2: OnlineTraceAt)
    requires
        oc.view.valid(),
        env.matches_view(oc.view, oc.ctx),
        oc.trace_at(tr),
        tr.k == tr.st.pc,
        tr.st.pc < oc.lines.len(),
        oc.lines[tr.st.pc as int] is Inst,
        sym_step_spec(env, oc.lines[tr.st.pc as int]->Inst_inst, r0, rd0) == Some((r1, rd1)),
        tr.st.mem == oc.view.mem,
        tr.iv == empty_ideal(),
        tr.ev == Seq::<MemoryEvent>::empty(),
        state_matches_sym(oc.view, env.layout, oc.ctx, tr.st, r0, rd0),
    ensures
        oc.trace_at(tr2),
        tr2.k == tr.k + 1 && tr2.st.pc == tr.st.pc + 1,
        tr2.iv == empty_ideal() && tr2.ev == Seq::<MemoryEvent>::empty(),
        tr2.st.mem == oc.view.mem && tr2.st.h == tr.st.h && tr2.st.f == tr.st.f && tr2.st.p
            == tr.st.p,
        state_matches_sym(oc.view, env.layout, oc.ctx, tr2.st, r1, rd1),
{
    let view = oc.view;
    let ctx = oc.ctx;
    let ec = oc.exec();
    let pc = tr.st.pc;
    assert(view.batch_prod > 0 && view.heads > 0 && view.kv_heads > 0 && view.per_group > 0
        && view.heads == view.kv_heads * view.per_group && 0 < view.seq_len <= 65536
        && view.batch_prod * view.heads * view.seq_len <= 16_777_216 && (view.out_dtype is Bf16
        || view.out_dtype is F32)) by {
        reveal(ThreadMemView::valid);
    }
    let inst = oc.lines[pc as int]->Inst_inst;
    let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctx);
    assert(0 <= b < view.batch_prod as int && 0 <= h < view.heads as int && 0 <= i
        < view.seq_len as int && 0 <= comp < 128) by {
        match env.layout {
            GridLayout::Interleaved1D { .. } => {
                lemma_mod_bound(ctx.coords.cta_x as int, view.heads as int);
                lemma_fundamental_div_mod(ctx.coords.cta_x as int, view.heads as int);
                assert(0 <= (ctx.coords.cta_x as int) / (view.heads as int) < view.seq_len as int)
                    by (nonlinear_arith)
                    requires
                        0 <= ctx.coords.cta_x < (view.heads * view.seq_len) as int,
                        view.heads > 0,
                        ctx.coords.cta_x as int == (view.heads as int) * ((ctx.coords.cta_x as int)
                            / (view.heads as int)) + (ctx.coords.cta_x as int) % (
                        view.heads as int),
                        0 <= (ctx.coords.cta_x as int) % (view.heads as int) < view.heads as int,
                ;
            },
            GridLayout::Factored3D { .. } => {},
        }
    }
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            lemma_step_ld_param_u64(ec, tr, dst_rd, param_id)
        },
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            lemma_step_ld_param_u32(ec, tr, dst_r, param_id)
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            if matches!(reg, SpecialReg::CtaIdX) {
                match env.layout {
                    GridLayout::Interleaved1D { h_bits } if h_bits == 0 => {
                        assert(pow2(0) == 1) by {
                            lemma2_to64();
                        }
                        lemma_div_basics(ctx.coords.cta_x as int);
                        assert(i == ctx.coords.cta_x as int);
                    },
                    _ => {},
                }
            }
            lemma_step_read_special(ec, tr, dst_r, reg)
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            let val = match src_u32 {
                U32Operand::Imm { val: c } => c as int,
                U32Operand::Reg { reg } => r0[reg.id as int].eval(view, env.layout, ctx),
            };
            lemma_step_mov_u32(ec, tr, dst_r, src_u32, val)
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            match env.layout {
                GridLayout::Interleaved1D { h_bits } => {
                    let sv = ctx.coords.cta_x as int;
                    lemma_step_and_pow2_mask(ec, tr, dst_r, src_r, h_bits as nat, mask, sv)
                },
                _ => tr,
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let sv_sym = r0[src_r.id as int];
            let sv = sv_sym.eval(view, env.layout, ctx);
            lemma_step_shr_u32(ec, tr, dst_r, src_r, shift, sv)
        },
        KernelInst::MadLoU32 { .. } | KernelInst::MulWideU32 { .. } | KernelInst::AddU64 { .. } => {
            lemma_prologue_step_wide(oc, env, tr, r0, rd0, r1, rd1)
        },
        _ => tr,
    }
}

/// Complete O(1) proof for the straight-line prologue `lines[0..end_pc]`.
pub(super) proof fn lemma_exec_prologue(
    oc: OnlineStepCtx,
    env: PrologueEnv,
    end_pc: nat,
    sym_r: Seq<SymU32>,
    sym_rd: Seq<SymU64>,
) -> (tr: OnlineTraceAt)
    requires
        oc.view.valid(),
        env.matches_view(oc.view, oc.ctx),
        spec_state_well_formed(oc.init),
        oc.init.pc == 0 && oc.init.mem == oc.view.mem,
        end_pc <= oc.lines.len(),
        sym_run_spec(env, oc.lines, end_pc, oc.init.r.len(), oc.init.rd.len()) == Some(
            (sym_r, sym_rd),
        ),
    ensures
        oc.trace_at(tr),
        tr.k == end_pc && tr.st.pc == end_pc,
        tr.iv == empty_ideal() && tr.ev == Seq::<MemoryEvent>::empty(),
        tr.st.mem == oc.view.mem && tr.st.h == oc.init.h && tr.st.f == oc.init.f && tr.st.p
            == oc.init.p,
        state_matches_sym(oc.view, env.layout, oc.ctx, tr.st, sym_r, sym_rd),
    decreases end_pc,
{
    if end_pc == 0 {
        lemma_trace_at_init(oc.exec())
    } else {
        let prev = (end_pc - 1) as nat;
        let (r0, rd0) = sym_run_spec(
            env,
            oc.lines,
            prev,
            oc.init.r.len(),
            oc.init.rd.len(),
        )->Some_0;
        let mid = lemma_exec_prologue(oc, env, prev, r0, rd0);
        lemma_prologue_step(oc, env, mid, r0, rd0, sym_r, sym_rd)
    }
}

/// Derive thread coordinate bounds, `env.out_dtype == view.out_dtype`, and
/// `KeyRowCalc::Mad` concrete register equality from `state_matches_sym`.
pub(super) proof fn lemma_prologue_coords_and_key_calc(
    view: ThreadMemView,
    env: PrologueEnv,
    ctx: ThreadContext,
    st: ThreadState,
    sym_r: Seq<SymU32>,
    sym_rd: Seq<SymU64>,
    kc: KeyRowCalc,
)
    requires
        view.valid(),
        env.matches_view(view, ctx),
        state_matches_sym(view, env.layout, ctx, st, sym_r, sym_rd),
        match kc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& kv_head_r.id < sym_r.len() && sym_is_kv_head(env, sym_r[kv_head_r.id as int])
                &&& match seq_op {
                    SeqOperand::Imm(v) => env.seq_const == Some(v),
                    SeqOperand::Reg(r) => r.id < sym_r.len() && sym_is_seq_len(
                        env,
                        sym_r[r.id as int],
                    ),
                }
            },
            KeyRowCalc::Add { .. } => false,
        },
    ensures
        ({
            let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctx);
            let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
            let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
            &&& env.out_dtype == view.out_dtype
            &&& 0 <= b < view.batch_prod as int && 0 <= h < view.heads as int
            &&& 0 <= i < view.seq_len as int && 0 <= comp < 128
            &&& 0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int
            &&& 0 <= kv_head < (view.batch_prod * view.kv_heads) as int
            &&& match kc {
                KeyRowCalc::Mad { kv_head_r, seq_op } => st.r[kv_head_r.id as int] == Some(kv_head)
                    && seq_op.holds(st, view.seq_len as int),
                KeyRowCalc::Add { .. } => false,
            }
        }),
{
    reveal(ThreadMemView::valid);
    let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctx);
    let g = h / (view.per_group as int);
    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
    let kv_head = b * (view.kv_heads as int) + g;
    match env.layout {
        GridLayout::Interleaved1D { .. } => {
            lemma_mod_bound(ctx.coords.cta_x as int, view.heads as int);
            lemma_fundamental_div_mod(ctx.coords.cta_x as int, view.heads as int);
            assert(0 <= i < view.seq_len as int) by (nonlinear_arith)
                requires
                    0 <= ctx.coords.cta_x < (view.heads * view.seq_len) as int,
                    view.heads > 0,
                    ctx.coords.cta_x as int == (view.heads as int) * i + h,
                    0 <= h < view.heads as int,
            ;
        },
        GridLayout::Factored3D { .. } => {},
    }
    lemma_fundamental_div_mod(h, view.per_group as int);
    lemma_mod_bound(h, view.per_group as int);
    assert(0 <= g < view.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= h < view.heads as int,
            view.heads == view.kv_heads * view.per_group,
            view.per_group > 0,
            h == (view.per_group as int) * g + h % (view.per_group as int),
            0 <= h % (view.per_group as int) < view.per_group as int,
    ;
    assert(0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int && 0 <= kv_head < (
    view.batch_prod * view.kv_heads) as int) by (nonlinear_arith)
        requires
            0 <= b < view.batch_prod as int,
            0 <= h < view.heads as int,
            0 <= g < view.kv_heads as int,
            0 <= i < view.seq_len as int,
            q_row == (b * (view.heads as int) + h) * (view.seq_len as int) + i,
            kv_head == b * (view.kv_heads as int) + g,
    ;
    match kc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => {
            let sk = sym_r[kv_head_r.id as int];
            assert(sk != SymU32::Unknown);
            if env.batch_is_one {
                assert(b == 0);
            }
            if env.per_group == 1 {
                lemma_div_basics(h);
                assert(g == h);
            }
            if env.kv_heads == 1 {
                assert(g == 0);
            }
            assert(sk.eval(view, env.layout, ctx) == kv_head);
            match seq_op {
                SeqOperand::Imm(_) => {},
                SeqOperand::Reg(sr) => {
                    assert(sym_r[sr.id as int] != SymU32::Unknown);
                },
            }
        },
        KeyRowCalc::Add { .. } => {},
    }
}

} // verus!
