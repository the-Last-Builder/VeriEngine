//! O(1) soundness proof for the straight-line prologue abstract interpreter.
use super::dot_match::*;
pub use super::prologue_sym::*;
use super::steps::*;
use super::steps_mem::*;
use verikernel_model::counted_loop::*;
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
        0 <= id < r.len() && r[id] != SymU32::Unknown ==> st.r[id] == Some(
            r[id].eval(view, layout, ctx),
        )
    &&& forall|id: int|
        0 <= id < rd.len() && rd[id] != SymU64::Unknown ==> st.rd[id] == Some(
            rd[id].eval(view, layout, ctx),
        )
}

proof fn lemma_prologue_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    env: PrologueEnv,
    pc: nat,
    pre: ThreadState,
    r0: Seq<SymU32>,
    rd0: Seq<SymU64>,
    r1: Seq<SymU32>,
    rd1: Seq<SymU64>,
) -> (post: ThreadState)
    requires
        view.valid(),
        env.matches_view(view, ctx),
        pc < lines.len(),
        lines[pc as int] is Inst,
        sym_step_spec(env, lines[pc as int]->Inst_inst, r0, rd0) == Some((r1, rd1)),
        spec_state_well_formed(pre),
        pre.pc == pc && pre.mem == view.mem,
        state_matches_sym(view, env.layout, ctx, pre, r0, rd0),
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(empty_ideal()),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
    ensures
        next_prefix(lines, ctx, init, pc + 1, post),
        spec_trace_state_after(lines, ctx, init, pc + 1) == post,
        ideal_after(lines, ctx, init, pc + 1) == Some(empty_ideal()),
        spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty(),
        spec_state_well_formed(post),
        post.pc == pc + 1 && post.mem == view.mem && post.h == pre.h && post.f == pre.f && post.p
            == pre.p,
        state_matches_sym(view, env.layout, ctx, post, r1, rd1),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(next_prefix);
    let inst = lines[pc as int]->Inst_inst;
    let ev0 = Seq::<MemoryEvent>::empty();
    let v0 = empty_ideal();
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
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            lemma_step_ld_param_u64(lines, ctx, init, pc, pre, v0, ev0, dst_rd, param_id);
            spec_with_pc(spec_set_rd(pre, dst_rd.id, ctx.params_u64[param_id] as int), pc + 1)
        },
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            lemma_step_ld_param_u32(lines, ctx, init, pc, pre, v0, ev0, dst_r, param_id);
            spec_with_pc(spec_set_r(pre, dst_r.id, ctx.params_u32[param_id] as int), pc + 1)
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            lemma_step_read_special(lines, ctx, init, pc, pre, v0, ev0, dst_r, reg);
            let sv = match reg {
                SpecialReg::TidX => ctx.coords.tid_x as int,
                SpecialReg::CtaIdX => ctx.coords.cta_x as int,
                SpecialReg::CtaIdY => ctx.coords.cta_y as int,
                SpecialReg::CtaIdZ => ctx.coords.cta_z as int,
                _ => 0,
            };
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
            spec_with_pc(spec_set_r(pre, dst_r.id, sv), pc + 1)
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            let val = match src_u32 {
                U32Operand::Imm { val: c } => c as int,
                U32Operand::Reg { reg } => r0[reg.id as int].eval(view, env.layout, ctx),
            };
            lemma_step_mov_u32(lines, ctx, init, pc, pre, v0, ev0, dst_r, src_u32, val);
            spec_with_pc(spec_set_r(pre, dst_r.id, val), pc + 1)
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            match env.layout {
                GridLayout::Interleaved1D { h_bits } => {
                    let sv = ctx.coords.cta_x as int;
                    lemma_step_and_pow2_mask(
                        lines,
                        ctx,
                        init,
                        pc,
                        pre,
                        v0,
                        ev0,
                        dst_r,
                        src_r,
                        h_bits as nat,
                        mask,
                        sv,
                    );
                    spec_with_pc(spec_set_r(pre, dst_r.id, h), pc + 1)
                },
                _ => pre,
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let sv_sym = r0[src_r.id as int];
            let sv = sv_sym.eval(view, env.layout, ctx);
            lemma_step_shr_u32(lines, ctx, init, pc, pre, v0, ev0, dst_r, src_r, shift, sv);
            spec_with_pc(spec_set_r(pre, dst_r.id, sv / (pow2(shift as nat) as int)), pc + 1)
        },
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
            lemma_step_mad_lo_u32(
                lines,
                ctx,
                init,
                pc,
                pre,
                v0,
                ev0,
                dst_r,
                a_r,
                b_u32,
                c_r,
                av,
                bv,
                cv,
            );
            spec_with_pc(spec_set_r(pre, dst_r.id, av * bv + cv), pc + 1)
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let lv = r0[lhs_r.id as int].eval(view, env.layout, ctx);
            lemma_step_mul_wide(lines, ctx, init, pc, pre, v0, ev0, dst_rd, lhs_r, val, lv);
            spec_with_pc(spec_set_rd(pre, dst_rd.id, lv * (val as int)), pc + 1)
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let lv = rd0[lhs_rd.id as int].eval(view, env.layout, ctx);
            let rv = rd0[rhs_rd.id as int].eval(view, env.layout, ctx);
            assert(0 <= lv + rv < 18446744073709551616) by (nonlinear_arith)
                requires
                    0 <= q_row < (view.batch_prod * view.heads * view.seq_len) as int,
                    0 <= comp < 128,
                    view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
                    0 <= view.q_base && view.q_base + 2 * (view.q_elems() as int)
                        <= 18446744073709551616,
                    0 <= view.out_base && view.out_base + (element::width(view.out_dtype) as int)
                        * (view.q_elems() as int) <= 18446744073709551616,
                    element::width(view.out_dtype) == (if view.out_dtype is Bf16 {
                        2nat
                    } else {
                        4nat
                    }),
                    lv + rv == view.q_base + 2 * (q_row * 128) || lv + rv == view.out_base + (
                    element::width(view.out_dtype) as int) * (q_row * 128) || lv + rv
                        == view.out_base + (element::width(view.out_dtype) as int) * (q_row * 128
                        + comp),
            ;
            lemma_step_add_u64(lines, ctx, init, pc, pre, v0, ev0, dst_rd, lhs_rd, rhs_rd, lv, rv);
            spec_with_pc(spec_set_rd(pre, dst_rd.id, lv + rv), pc + 1)
        },
        _ => pre,
    }
}

/// Complete O(1) proof for the straight-line prologue `lines[0..end_pc]`.
pub(super) proof fn lemma_exec_prologue(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    view: ThreadMemView,
    env: PrologueEnv,
    end_pc: nat,
    sym_r: Seq<SymU32>,
    sym_rd: Seq<SymU64>,
) -> (post: ThreadState)
    requires
        view.valid(),
        env.matches_view(view, ctx),
        spec_state_well_formed(init),
        init.pc == 0 && init.mem == view.mem,
        end_pc <= lines.len(),
        sym_run_spec(env, lines, end_pc, init.r.len(), init.rd.len()) == Some((sym_r, sym_rd)),
    ensures
        next_prefix(lines, ctx, init, end_pc, post),
        spec_trace_state_after(lines, ctx, init, end_pc) == post,
        ideal_after(lines, ctx, init, end_pc) == Some(empty_ideal()),
        spec_collect_trace_events(lines, ctx, init, end_pc) == Seq::<MemoryEvent>::empty(),
        spec_state_well_formed(post),
        post.pc == end_pc && post.mem == view.mem && post.h == init.h && post.f == init.f && post.p
            == init.p,
        state_matches_sym(view, env.layout, ctx, post, sym_r, sym_rd),
    decreases end_pc,
{
    if end_pc == 0 {
        assert(next_prefix(lines, ctx, init, 0, init)) by {
            reveal(next_prefix);
        }
        init
    } else {
        let prev = (end_pc - 1) as nat;
        let (r0, rd0) = sym_run_spec(env, lines, prev, init.r.len(), init.rd.len())->Some_0;
        let mid = lemma_exec_prologue(lines, ctx, init, view, env, prev, r0, rd0);
        lemma_prologue_step(lines, ctx, init, view, env, prev, mid, r0, rd0, sym_r, sym_rd)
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
