//! Executable 32-bit integer/bit-manipulation symbolic step functions with
//! inline `pure_step_valid` proofs.
use super::sym_arith::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CoreLaunch, CoreParamKind, SwizzleKind};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: step loads, specials, moves, and `SmemBase`.
pub fn step_u32_load_mov(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            if (dst_r.id as usize) >= st.r.len() || (param_id as usize) >= l.params.len() {
                return None;
            }
            let dim_id = match l.params[param_id as usize].kind {
                CoreParamKind::ScalarDim { dim_id } => dim_id,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, SymU32::Dim(dim_id));
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    reveal(parameters_valid);
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let _ = l.params@[param_id as int];
                    let v = ctx.params_u32[param_id] as int;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            if (dst_r.id as usize) >= st.r.len() {
                return None;
            }
            let sym = match reg {
                SpecialReg::TidX => SymU32::TidX,
                SpecialReg::LaneId => SymU32::LaneId,
                SpecialReg::CtaIdX => SymU32::Cta(GridAxis::X),
                SpecialReg::CtaIdY => SymU32::Cta(GridAxis::Y),
                SpecialReg::CtaIdZ => SymU32::Cta(GridAxis::Z),
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, sym);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let v = eval_sym_u32(&s, l, &inp, place, ctx, ec, sym)->Some_0;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            if (dst_r.id as usize) >= st.r.len() {
                return None;
            }
            let sym = match read_u32_sym(st, src_u32) {
                Some(v) => v,
                None => return None,
            };
            match sym {
                SymU32::Const(_)
                | SymU32::TidX
                | SymU32::LaneId
                | SymU32::WarpId
                | SymU32::QuadId
                | SymU32::LaneMod4
                | SymU32::PairCol
                | SymU32::LaneMod16
                | SymU32::LaneBit4Plus(_)
                | SymU32::LaneMod8
                | SymU32::Cta(_)
                | SymU32::Dim(_)
                | SymU32::TileBase { .. }
                | SymU32::LocalRow { .. }
                | SymU32::GlobalRow(_)
                | SymU32::GlobalCol(_)
                | SymU32::BatchRow { .. }
                | SymU32::RowStride { .. }
                | SymU32::FlatOut(_)
                | SymU32::LoopK
                | SymU32::LoopKNext
                | SymU32::RingSlot
                | SymU32::RingSlotOff8
                | SymU32::RingSlotScaled { .. }
                | SymU32::RingSlotPlus1
                | SymU32::RingSlotAdv
                | SymU32::RingParity
                | SymU32::RingParityFlip
                | SymU32::RingParityAdv
                | SymU32::RingEmptyParityAdv => {},
                SymU32::SmemAddr { region, .. } if region == env.full_region || region
                    == env.empty_region || region == env.arena_region => {},
                _ => return None,
            }
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, sym);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    match src_u32 {
                        U32Operand::Imm { val } => {
                            lemma_agrees_update_r(
                                st,
                                &next,
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                                dst_r.id,
                                val as int,
                                th.pc + 1,
                            );
                        },
                        U32Operand::Reg { reg } => {
                            let v = eval_sym_u32(&s, l, &inp, place, ctx, ec, sym)->Some_0;
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, v);
                            lemma_agrees_update_r(
                                st,
                                &next,
                                &s,
                                l,
                                &inp,
                                place,
                                ctx,
                                ec,
                                th,
                                iv,
                                dst_r.id,
                                v,
                                th.pc + 1,
                            );
                        },
                    }
                }
            }
            Some(next)
        },
        KernelInst::SmemBase { dst_r, region_id } => {
            if (dst_r.id as usize) >= st.r.len() {
                return None;
            }
            if !(region_id == env.full_region || region_id == env.empty_region || region_id
                == env.arena_region) {
                return None;
            }
            let mut next = st.clone_file();
            next.r.set(
                dst_r.id as usize,
                SymU32::SmemAddr { region: region_id, slot_stride: 0, const_off: 0 },
            );
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match placement::general_binding(l, place, region_id) {
                    Some(r) => (dst_r.id as int) < th.r.len() && next.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1),
                        iv,
                    ),
                    None => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let r = placement::general_binding(l, place, region_id)->Some_0;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        r.base as int,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step bitwise shifts, masks, and XORs.
pub fn step_u32_bit(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[src_r.id as usize];
            let res = match (lv, shift) {
                (SymU32::TidX, 5) => SymU32::WarpId,
                (SymU32::LaneId, 2) => SymU32::QuadId,
                (SymU32::SmemAddr { region, slot_stride, const_off }, 4) if region
                    == env.arena_region || region == env.full_region || region
                    == env.empty_region => SymU32::GmmaShr4 { region, slot_stride, const_off },
                (SymU32::SmemLinOff { row_kind, row_bytes, col_off }, 7) => SymU32::SmemSwzShr7 {
                    row_kind,
                    row_bytes,
                    col_off,
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let sv = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, src_r, sv);
                    reveal_with_fuel(spec_shr_iter, 8);
                    match (lv, shift) {
                        (SymU32::TidX, 5) => {
                            assert(spec_shr_iter(sv, 5) == sv / 32);
                            lemma_small_mod((sv / 32) as nat, 4294967296nat);
                        },
                        (SymU32::LaneId, 2) => {
                            assert(spec_shr_iter(sv, 2) == sv / 4);
                            lemma_small_mod((sv / 4) as nat, 4294967296nat);
                        },
                        (SymU32::SmemAddr { .. }, 4) => {
                            assert(spec_shr_iter(sv, 4) == sv / 16);
                            lemma_small_mod((sv / 16) as nat, 4294967296nat);
                        },
                        (SymU32::SmemLinOff { .. }, 7) => {
                            assert(spec_shr_iter(sv, 7) == sv / 128);
                            lemma_small_mod((sv / 128) as nat, 4294967296nat);
                        },
                        _ => {},
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `AndB32` for lane/tid masks.
pub fn step_u32_and(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[src_r.id as usize];
            let res = match (lv, mask) {
                (SymU32::TidX, 3) | (SymU32::LaneId, 3) => SymU32::LaneMod4,
                (SymU32::TidX, 15) | (SymU32::LaneId, 15) => SymU32::LaneMod16,
                (SymU32::TidX, 7) | (SymU32::LaneId, 7) => SymU32::LaneMod8,
                (SymU32::TidX, 16) | (SymU32::LaneId, 16) => SymU32::LaneBit4Plus(0),
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let sv = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, src_r, sv);
                    lemma_and_b32(sv as u32, mask);
                    lemma_and_mask_props(sv as u32);
                    lemma_tid_lane_mods(ctx.coords.tid_x as int, ctx.coords.lane_id as int);
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `AndB32` for WGMMA low-14 and swizzle masks.
pub fn step_u32_and_mask(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    hide(spec_and_b32);
    hide(eval_sym_u32);
    hide(LocalMatRow::eval_row);
    hide(LocalMatRow::eval_col_base);
    match *inst {
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[src_r.id as usize];
            let res = match (lv, mask) {
                (SymU32::GmmaShr4 { region, slot_stride, const_off }, 0x3fff) if region
                    == env.arena_region => SymU32::GmmaLo14 { region, slot_stride, const_off },
                (SymU32::SmemSwzShr7 { row_kind, row_bytes, col_off }, 1)
                | (SymU32::SmemSwzShr7 { row_kind, row_bytes, col_off }, 3)
                | (SymU32::SmemSwzShr7 { row_kind, row_bytes, col_off }, 7) => SymU32::SmemSwzMask {
                    row_kind,
                    row_bytes,
                    col_off,
                    mask,
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let sv = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    assert(eval_sym_u32(&s, l, &inp, place, ctx, ec, lv) == Some(sv)) by {
                        reveal(eval_sym_u32);
                    }
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, src_r, sv);
                    lemma_and_b32(sv as u32, mask);
                    assert(spec_eval_and_b32(th, src_r, mask) == Ok(((sv as u32) & mask) as int));
                    let out_v = ((sv as u32) & mask) as int;
                    assert(eval_sym_u32(&s, l, &inp, place, ctx, ec, res) == Some(out_v)) by {
                        reveal(eval_sym_u32);
                        if let SymU32::GmmaShr4 { region, slot_stride, const_off } = lv {
                            let slot = (ec.iter % ec.stages) as int;
                            let base = region_base_addr(l, place, region)->Some_0;
                            let addr = base + slot * (slot_stride as int) + (const_off as int);
                            assert(sv == addr / 16 && mask == 0x3fff);
                            lemma_and_mask_props(sv as u32);
                            lemma_mod_breakdown(addr, 16, 16384);
                            lemma_fundamental_div_mod_converse(
                                addr % 262144,
                                16,
                                sv % 16384,
                                addr % 16,
                            );
                        }
                    }
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `ShlB32` and `XorB32`.
pub fn step_u32_shl_xor(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[src_r.id as usize];
            let res = match (lv, shift) {
                (SymU32::LaneMod4, 1) => SymU32::PairCol,
                (SymU32::WarpId, 4) => SymU32::LocalRow { warp_mul: 16, use_quad: false, extra: 0 },
                (SymU32::RingSlot, 3) => SymU32::RingSlotOff8,
                (SymU32::SmemSwzMask { row_kind, row_bytes, col_off, mask }, 4) => {
                    let sw = if mask == 1 {
                        SwizzleKind::Xor32B
                    } else if mask == 3 {
                        SwizzleKind::Xor64B
                    } else if mask == 7 {
                        SwizzleKind::Xor128B
                    } else {
                        return None;
                    };
                    SymU32::SmemSwzShift { row_kind, row_bytes, col_off, swizzle: sw }
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let sv = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, src_r, sv);
                    match (lv, shift) {
                        (SymU32::LaneMod4, 1) => {
                            lemma_shl_small(sv);
                            lemma_small_mod((2 * sv) as nat, 4294967296nat);
                        },
                        (SymU32::WarpId, 4) => {
                            lemma_shl_small(sv);
                            lemma_small_mod((16 * sv) as nat, 4294967296nat);
                        },
                        (SymU32::RingSlot, 3) => {
                            let rf = placement::general_binding(l, place, env.full_region)->Some_0;
                            lemma_mod_bound(ec.iter as int, ec.stages as int);
                            assert(0 <= sv < env.ring_stages as int);
                            assert((env.ring_stages as int) * 8 <= rf.bytes as int);
                            assert(spec_shl_iter(sv, 3) == 8 * sv) by {
                                reveal_with_fuel(spec_shl_iter, 4);
                                lemma_small_mod((2 * sv) as nat, 4294967296nat);
                                lemma_small_mod((4 * sv) as nat, 4294967296nat);
                                lemma_small_mod((8 * sv) as nat, 4294967296nat);
                            }
                            lemma_small_mod((8 * sv) as nat, 4294967296nat);
                        },
                        (SymU32::SmemSwzMask { row_kind, row_bytes, col_off, mask }, 4) => {
                            let off = row_kind.eval_row(ctx) * (row_bytes as int)
                                + row_kind.eval_col_base(ctx) + (col_off as int);
                            let q: u32 = (off / 128) as u32;
                            assert((q & mask) <= 7u32) by (bit_vector)
                                requires
                                    mask == 1u32 || mask == 3u32 || mask == 7u32,
                            ;
                            lemma_shl_small(sv);
                            lemma_small_mod((16 * sv) as nat, 4294967296nat);
                        },
                        _ => {},
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `XorB32`.
pub fn step_u32_xor(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (lv, rv) {
                (SymU32::RingParity, SymU32::Const(1)) => SymU32::RingParityFlip,
                (SymU32::RingParityFlip, SymU32::Const(1)) => SymU32::RingParity,
                (
                    SymU32::SmemLinOff { row_kind, row_bytes, col_off },
                    SymU32::SmemSwzShift { row_kind: rk2, row_bytes: rb2, col_off: co2, swizzle },
                ) if eq_local_mat_row(row_kind, rk2) && row_bytes == rb2 && row_bytes > 0 && col_off
                    == co2
                    && matches!(
                        swizzle,
                        SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B
                    )
                    && (row_bytes as u64) * 16 + (col_off as u64) + 16 < 1048576 => {
                    SymU32::SmemSwzOff { row_kind, row_bytes, col_off, swizzle }
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let par = ((ec.iter / ec.stages) % 2) as int;
                    lemma_mod_bound((ec.iter / ec.stages) as int, 2);
                    let pu = par as u32;
                    match (lv, rv) {
                        (SymU32::RingParity, SymU32::Const(1)) => {
                            lemma_xor_b32(pu, 1u32);
                            assert((pu ^ 1u32) == (1u32 - pu)) by (bit_vector)
                                requires
                                    pu == 0u32 || pu == 1u32,
                            ;
                        },
                        (SymU32::RingParityFlip, SymU32::Const(1)) => {
                            let inv = (1u32 - pu) as u32;
                            lemma_xor_b32(inv, 1u32);
                            assert((inv ^ 1u32) == pu) by (bit_vector)
                                requires
                                    pu == 0u32 || pu == 1u32,
                                    inv == 1u32 - pu,
                            ;
                        },
                        (
                            SymU32::SmemLinOff { row_kind, row_bytes, col_off },
                            SymU32::SmemSwzShift { swizzle, .. },
                        ) => {
                            assert(0 <= lval < 16 * (row_bytes as int) + (col_off as int) + 16)
                                by (nonlinear_arith)
                                requires
                                    0 <= row_kind.eval_row(ctx) < 16,
                                    0 <= row_kind.eval_col_base(ctx) <= 16,
                                    row_bytes > 0,
                                    lval == row_kind.eval_row(ctx) * (row_bytes as int)
                                        + row_kind.eval_col_base(ctx) + (col_off as int),
                            ;
                            lemma_xor_swizzle_eq(lval, swizzle);
                        },
                        _ => {},
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `MulLoU32` and `MadLoU32` with inline `pure_step_valid` proof.
pub fn step_u32_mul_mad(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => {
            if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (lv, rv) {
                (SymU32::Cta(ax), SymU32::Const(tile)) if (eq_axis(ax, env.m_axis) && tile
                    == env.tile_m) || (eq_axis(ax, env.n_axis) && tile == env.tile_n) => {
                    SymU32::TileBase { axis: ax, tile }
                },
                (SymU32::WarpId, SymU32::Const(16)) => SymU32::LocalRow {
                    warp_mul: 16,
                    use_quad: false,
                    extra: 0,
                },
                (SymU32::RingSlot, SymU32::Const(stride)) if stride == env.slot_stride => {
                    SymU32::RingSlotScaled { stride }
                },
                (SymU32::GlobalRow(r), rhs) if check_row_in_tile(env, r) && sym_matches_dim(
                    rhs,
                    env.n_dim,
                ) => SymU32::RowStride {
                    batch_axis: None,
                    m_dim: env.m_dim,
                    n_dim: env.n_dim,
                    row: r,
                },
                (SymU32::BatchRow { batch, m_dim, row }, rhs) if eq_dim_source(m_dim, env.m_dim)
                    && check_row_in_tile(env, row) && match env.batch_dim {
                    Some((eba, _)) => eq_axis(batch, eba),
                    None => false,
                } && sym_matches_dim(rhs, env.n_dim) => SymU32::RowStride {
                    batch_axis: Some(batch),
                    m_dim,
                    n_dim: env.n_dim,
                    row,
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.arena_region);
                    let b = match env.batch_dim {
                        None => 1int,
                        Some((_, bd)) => bd.eval(&inp),
                    };
                    let m = env.m_dim.eval(&inp);
                    let n = env.n_dim.eval(&inp);
                    assert(0 <= b * m * n < 4294967296) by (nonlinear_arith)
                        requires
                            1 <= b && 1 <= m && 1 <= n && env.out_elem_bytes >= 2,
                            b * m * n * (env.out_elem_bytes as int) < 4294967296,
                    ;
                    match lv {
                        SymU32::Cta(ax) => {
                            let tile = res->TileBase_tile;
                            assert((ax.eval(ctx) + 1) * (tile as int) == ax.eval(ctx) * (
                            tile as int) + (tile as int)) by (nonlinear_arith);
                            assert(out_v <= m || out_v <= n);
                            assert(m <= b * m * n && n <= b * m * n) by (nonlinear_arith)
                                requires
                                    1 <= b && 1 <= m && 1 <= n,
                            ;
                        },
                        SymU32::WarpId => {
                            assert(0 <= (ctx.coords.tid_x as int) / 32 < 4);
                            assert(out_v == ((ctx.coords.tid_x as int) / 32) * 16);
                            assert(0 <= out_v < 64);
                        },
                        SymU32::RingSlot => {
                            let slot = (ec.iter % ec.stages) as int;
                            lemma_mod_bound(ec.iter as int, ec.stages as int);
                            assert(slot * (env.slot_stride as int) <= (env.ring_stages as int) * (
                            env.slot_stride as int)) by (nonlinear_arith)
                                requires
                                    0 <= slot < env.ring_stages as int,
                                    env.slot_stride >= 0,
                            ;
                        },
                        SymU32::GlobalRow(r) => {
                            lemma_row_eval_bounded(&s, l, &inp, place, ctx, ec, *env, r);
                            assert(r.eval(ctx) * n < b * m * n) by (nonlinear_arith)
                                requires
                                    0 <= r.eval(ctx) < m && 1 <= b && 1 <= n,
                            ;
                        },
                        SymU32::BatchRow { batch, row, .. } => {
                            lemma_row_eval_bounded(&s, l, &inp, place, ctx, ec, *env, row);
                            assert((batch.eval(ctx) * m + row.eval(ctx)) * n < b * m * n)
                                by (nonlinear_arith)
                                requires
                                    0 <= batch.eval(ctx) < b && 0 <= row.eval(ctx) < m && 1 <= n,
                            ;
                        },
                        _ => {},
                    }
                    assert(out_v == lval * rval);
                    lemma_small_mod(out_v as nat, 4294967296nat);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `MadLoU32` with inline `pure_step_valid` proof.
pub fn step_u32_mad(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            if (dst_r.id as usize) >= st.r.len() || (a_r.id as usize) >= st.r.len() || (
            c_r.id as usize) >= st.r.len() {
                return None;
            }
            let av = st.r[a_r.id as usize];
            let bv = match read_u32_sym(st, b_u32) {
                Some(x) => x,
                None => return None,
            };
            let cv = st.r[c_r.id as usize];
            let res = match (av, bv, cv) {
                (SymU32::WarpId, SymU32::Const(16), SymU32::QuadId) => SymU32::LocalRow {
                    warp_mul: 16,
                    use_quad: true,
                    extra: 0,
                },
                (
                    SymU32::RingSlot,
                    SymU32::Const(stride),
                    SymU32::SmemAddr { region, slot_stride: 0, const_off },
                ) if region == env.arena_region && stride == env.slot_stride && const_off
                    < env.slot_stride => SymU32::SmemAddr {
                    region,
                    slot_stride: stride,
                    const_off,
                },
                (SymU32::LaneMod16, SymU32::Const(rb), SymU32::LaneBit4Plus(co)) if rb > 0 && rb
                    <= 256 && co <= 256 && (16 * (rb as u64) + (co as u64) + 16) <= (
                env.slot_stride as u64) => SymU32::SmemLinOff {
                    row_kind: LocalMatRow::Lane16,
                    row_bytes: rb,
                    col_off: co,
                },
                (SymU32::LaneMod8, SymU32::Const(rb), SymU32::LaneBit4Plus(co)) if rb > 0 && rb
                    <= 256 && co <= 256 && (8 * (rb as u64) + (co as u64) + 16) <= (
                env.slot_stride as u64) => SymU32::SmemLinOff {
                    row_kind: LocalMatRow::Lane8,
                    row_bytes: rb,
                    col_off: co,
                },
                (SymU32::Cta(ba), b_rhs, SymU32::GlobalRow(r)) if match env.batch_dim {
                    Some((eba, _)) => eq_axis(ba, eba),
                    None => false,
                } && sym_matches_dim(b_rhs, env.m_dim) && check_row_in_tile(env, r) => {
                    SymU32::BatchRow { batch: ba, m_dim: env.m_dim, row: r }
                },
                (SymU32::GlobalRow(r), n_rhs, SymU32::GlobalCol(c)) if env.batch_dim.is_none()
                    && check_row_in_tile(env, r) && check_col_in_tile(env, c) && sym_matches_dim(
                    n_rhs,
                    env.n_dim,
                ) => SymU32::FlatOut(
                    FlatOutSpec {
                        batch_axis: None,
                        m_dim: env.m_dim,
                        n_dim: env.n_dim,
                        row: r,
                        col: c,
                    },
                ),
                (
                    SymU32::BatchRow { batch, m_dim, row },
                    n_rhs,
                    SymU32::GlobalCol(c),
                ) if eq_dim_source(m_dim, env.m_dim) && match env.batch_dim {
                    Some((eba, _)) => eq_axis(batch, eba),
                    None => false,
                } && check_row_in_tile(env, row) && check_col_in_tile(env, c) && sym_matches_dim(
                    n_rhs,
                    env.n_dim,
                ) => SymU32::FlatOut(
                    FlatOutSpec { batch_axis: Some(batch), m_dim, n_dim: env.n_dim, row, col: c },
                ),
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let aval = eval_sym_u32(&s, l, &inp, place, ctx, ec, av)->Some_0;
                    let bval = eval_sym_u32(&s, l, &inp, place, ctx, ec, bv)->Some_0;
                    let cval = eval_sym_u32(&s, l, &inp, place, ctx, ec, cv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, a_r, aval);
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, c_r, cval);
                    match b_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, bval);
                        },
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.arena_region);
                    let b = match env.batch_dim {
                        None => 1int,
                        Some((_, bd)) => bd.eval(&inp),
                    };
                    let m = env.m_dim.eval(&inp);
                    let n = env.n_dim.eval(&inp);
                    assert(0 <= b * m * n < 4294967296) by (nonlinear_arith)
                        requires
                            1 <= b && 1 <= m && 1 <= n && env.out_elem_bytes >= 2,
                            b * m * n * (env.out_elem_bytes as int) < 4294967296,
                    ;
                    match res {
                        SymU32::SmemAddr { region, slot_stride, const_off } => {
                            let slot = (ec.iter % ec.stages) as int;
                            lemma_mod_bound(ec.iter as int, ec.stages as int);
                            assert(slot * (slot_stride as int) + (const_off as int) < (
                            env.ring_stages as int) * (slot_stride as int)) by (nonlinear_arith)
                                requires
                                    0 <= slot < env.ring_stages as int,
                                    0 <= const_off < slot_stride,
                            ;
                        },
                        SymU32::BatchRow { batch, row, .. } => {
                            lemma_row_eval_bounded(&s, l, &inp, place, ctx, ec, *env, row);
                            assert(batch.eval(ctx) * m + row.eval(ctx) < b * m) by (nonlinear_arith)
                                requires
                                    0 <= batch.eval(ctx) < b && 0 <= row.eval(ctx) < m,
                            ;
                            assert(b * m <= b * m * n) by (nonlinear_arith)
                                requires
                                    1 <= b && 1 <= m && 1 <= n,
                            ;
                        },
                        SymU32::FlatOut(fo) => {
                            lemma_flat_out_eval_bounded(&s, l, &inp, place, ctx, ec, *env, fo);
                        },
                        SymU32::SmemLinOff { row_kind, row_bytes, col_off } => {
                            assert(0 <= row_kind.eval_row(ctx) < 16);
                            assert(0 <= row_kind.eval_col_base(ctx) <= 16);
                            assert(0 <= out_v <= 16 * (row_bytes as int) + 16 + (col_off as int))
                                by (nonlinear_arith)
                                requires
                                    0 <= row_kind.eval_row(ctx) < 16,
                                    0 <= row_kind.eval_col_base(ctx) <= 16,
                                    row_bytes > 0,
                                    out_v == row_kind.eval_row(ctx) * (row_bytes as int)
                                        + row_kind.eval_col_base(ctx) + (col_off as int),
                            ;
                        },
                        _ => {},
                    }
                    assert(out_v == aval * bval + cval);
                    lemma_small_mod(out_v as nat, 4294967296nat);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step coordinate/loop/ring `AddU32` with inline `pure_step_valid` proof.
pub fn step_u32_add_coord(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (lv, rv) {
                (
                    SymU32::LocalRow { warp_mul, use_quad: false, extra: 0 },
                    SymU32::QuadId,
                ) if warp_mul <= 64 => SymU32::LocalRow { warp_mul, use_quad: true, extra: 0 },
                (
                    SymU32::TileBase { axis, tile },
                    SymU32::LocalRow { warp_mul, use_quad, extra },
                ) if check_row_in_tile(
                    env,
                    ThreadRowSpec { axis, tile, warp_mul, use_quad, extra_row: extra },
                ) => SymU32::GlobalRow(
                    ThreadRowSpec { axis, tile, warp_mul, use_quad, extra_row: extra },
                ),
                (SymU32::TileBase { axis, tile }, SymU32::QuadId) if check_row_in_tile(
                    env,
                    ThreadRowSpec { axis, tile, warp_mul: 0, use_quad: true, extra_row: 0 },
                ) => SymU32::GlobalRow(
                    ThreadRowSpec { axis, tile, warp_mul: 0, use_quad: true, extra_row: 0 },
                ),
                (SymU32::TileBase { axis, tile }, SymU32::PairCol) if check_col_in_tile(
                    env,
                    ThreadColSpec { axis, tile, use_pair: true, extra_col: 0 },
                ) => SymU32::GlobalCol(ThreadColSpec { axis, tile, use_pair: true, extra_col: 0 }),
                (SymU32::GlobalRow(r), SymU32::Const(d)) if (r.extra_row as u64) + (d as u64) < (
                env.tile_m as u64) && check_row_in_tile(
                    env,
                    ThreadRowSpec { extra_row: r.extra_row + d, ..r },
                ) => SymU32::GlobalRow(ThreadRowSpec { extra_row: r.extra_row + d, ..r }),
                (SymU32::GlobalCol(c), SymU32::Const(d)) if (c.extra_col as u64) + (d as u64) < (
                env.tile_n as u64) && check_col_in_tile(
                    env,
                    ThreadColSpec { extra_col: c.extra_col + d, ..c },
                ) => SymU32::GlobalCol(ThreadColSpec { extra_col: c.extra_col + d, ..c }),
                (SymU32::LaneBit4Plus(off), SymU32::Const(d)) if (off as u64) + (d as u64)
                    <= 256 => { SymU32::LaneBit4Plus(off + d) },
                (
                    SymU32::RowStride { batch_axis, m_dim, n_dim, row },
                    SymU32::GlobalCol(c),
                ) if check_flat_out_in_bounds(
                    env,
                    FlatOutSpec { batch_axis, m_dim, n_dim, row, col: c },
                ) => SymU32::FlatOut(FlatOutSpec { batch_axis, m_dim, n_dim, row, col: c }),
                (SymU32::LoopK, SymU32::Const(step)) if step == env.tile_k => SymU32::LoopKNext,
                (SymU32::RingSlot, SymU32::Const(1)) => SymU32::RingSlotPlus1,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.full_region);
                    let slot = (ec.iter % ec.stages) as int;
                    lemma_mod_bound(ec.iter as int, ec.stages as int);
                    let b = match env.batch_dim {
                        None => 1int,
                        Some((_, bd)) => bd.eval(&inp),
                    };
                    let m = env.m_dim.eval(&inp);
                    let n = env.n_dim.eval(&inp);
                    assert(0 <= b * m * n < 4294967296) by (nonlinear_arith)
                        requires
                            1 <= b && 1 <= m && 1 <= n && env.out_elem_bytes >= 2,
                            b * m * n * (env.out_elem_bytes as int) < 4294967296,
                    ;
                    match res {
                        SymU32::LocalRow { warp_mul, .. } => {
                            assert(0 <= out_v < 4294967296) by (nonlinear_arith)
                                requires
                                    0 <= (ctx.coords.tid_x as int) / 32 < 4,
                                    0 <= (ctx.coords.lane_id as int) / 4 < 8,
                                    0 <= warp_mul <= 64,
                                    out_v == ((ctx.coords.tid_x as int) / 32) * (warp_mul as int)
                                        + (ctx.coords.lane_id as int) / 4,
                            ;
                        },
                        SymU32::GlobalRow(r) => {
                            lemma_row_eval_bounded(&s, l, &inp, place, ctx, ec, *env, r);
                            assert(m <= b * m * n) by (nonlinear_arith)
                                requires
                                    1 <= b && 1 <= m && 1 <= n,
                            ;
                        },
                        SymU32::GlobalCol(c) => {
                            lemma_col_eval_bounded(&s, l, &inp, place, ctx, ec, *env, c);
                            assert(n <= b * m * n) by (nonlinear_arith)
                                requires
                                    1 <= b && 1 <= m && 1 <= n,
                            ;
                        },
                        SymU32::FlatOut(fo) => {
                            lemma_flat_out_eval_bounded(&s, l, &inp, place, ctx, ec, *env, fo);
                        },
                        SymU32::LoopKNext => {
                            assert(((ec.iter + 1) * ec.tile_k) as int == (ec.iter
                                * ec.tile_k) as int + (ec.tile_k as int)) by (nonlinear_arith);
                        },
                        SymU32::RingSlotPlus1 => {
                            let rf = placement::general_binding(l, place, env.full_region)->Some_0;
                            assert(slot + 1 <= env.ring_stages as int);
                            assert((env.ring_stages as int) * 8 <= rf.bytes as int);
                        },
                        _ => {},
                    }
                    assert(out_v == lval + rval);
                    lemma_small_mod(out_v as nat, 4294967296nat);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step arena linear shared-memory `AddU32`.
pub fn step_u32_add_smem(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (lv, rv) {
                (SymU32::SmemAddr { region, slot_stride, const_off }, SymU32::Const(d)) if region
                    == env.arena_region && (slot_stride == 0 || slot_stride == env.slot_stride) && (
                const_off as u64) + (d as u64) < (env.slot_stride as u64) => SymU32::SmemAddr {
                    region,
                    slot_stride,
                    const_off: const_off + d,
                },
                (
                    SymU32::SmemAddr { region, slot_stride: 0, const_off },
                    SymU32::RingSlotScaled { stride },
                ) if region == env.arena_region && stride == env.slot_stride && const_off
                    < env.slot_stride => SymU32::SmemAddr {
                    region,
                    slot_stride: stride,
                    const_off,
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.arena_region);
                    let slot = (ec.iter % ec.stages) as int;
                    lemma_mod_bound(ec.iter as int, ec.stages as int);
                    let ss = res->SmemAddr_slot_stride;
                    let co = res->SmemAddr_const_off;
                    assert(slot * (ss as int) + (co as int) < (env.ring_stages as int) * (
                    env.slot_stride as int)) by (nonlinear_arith)
                        requires
                            0 <= slot < env.ring_stages as int,
                            ss == 0 || ss == env.slot_stride,
                            0 <= co < env.slot_stride,
                    ;
                    assert(out_v == lval + rval);
                    lemma_small_mod(out_v as nat, 4294967296nat);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step barrier-ring shared-memory `AddU32`.
pub fn step_u32_add_bar(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (lv, rv) {
                (SymU32::SmemAddr { region, slot_stride: 0, const_off: 0 }, SymU32::Const(d)) if (
                region == env.full_region || region == env.empty_region) && (d as u64) < (
                env.ring_stages as u64) * 8 => SymU32::SmemAddr {
                    region,
                    slot_stride: 0,
                    const_off: d,
                },
                (
                    SymU32::SmemAddr { region, slot_stride: 0, const_off: 0 },
                    SymU32::RingSlotOff8,
                ) if region == env.full_region || region == env.empty_region => SymU32::SmemAddr {
                    region,
                    slot_stride: 8,
                    const_off: 0,
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.full_region);
                    let _ = placement::general_binding(l, place, env.empty_region);
                    let slot = (ec.iter % ec.stages) as int;
                    lemma_mod_bound(ec.iter as int, ec.stages as int);
                    assert(out_v == lval + rval);
                    lemma_small_mod(out_v as nat, 4294967296nat);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step swizzled shared-memory `AddU32` with inline `pure_step_valid` proof.
pub fn step_u32_add_smem_swz(
    st: &SymRegFile,
    inst: &KernelInst,
    l: &CoreLaunch,
    env: &SymEnv,
) -> (out: Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
                return None;
            }
            let lv = st.r[lhs_r.id as usize];
            let rv = match read_u32_sym(st, rhs_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (lv, rv) {
                (
                    SymU32::SmemAddr { region, slot_stride, const_off },
                    SymU32::SmemSwzOff { row_kind, row_bytes, col_off, swizzle },
                ) if region == env.arena_region && slot_stride == env.slot_stride && row_bytes > 0
                    && matches!(
                        swizzle,
                        SwizzleKind::Xor32B | SwizzleKind::Xor64B | SwizzleKind::Xor128B
                    )
                    && const_off % 128 == 0 && (const_off as u64) + 16 * (row_bytes as u64) + (
                col_off as u64) + 16 + 128 <= (env.slot_stride as u64) => {
                    SymU32::SmemSwzAddr {
                        region,
                        slot_stride,
                        tile_off: const_off,
                        row_kind,
                        row_bytes,
                        col_off,
                        swizzle,
                    }
                },
                (
                    SymU32::SmemAddr { region, slot_stride, const_off },
                    SymU32::SmemLinOff { row_kind, row_bytes, col_off },
                ) if region == env.arena_region && slot_stride == env.slot_stride && row_bytes > 0
                    && (const_off as u64) + 16 * (row_bytes as u64) + (col_off as u64) + 16 <= (
                env.slot_stride as u64) => SymU32::SmemSwzAddr {
                    region,
                    slot_stride,
                    tile_off: const_off,
                    row_kind,
                    row_bytes,
                    col_off,
                    swizzle: SwizzleKind::Linear,
                },
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let lval = eval_sym_u32(&s, l, &inp, place, ctx, ec, lv)->Some_0;
                    let rval = eval_sym_u32(&s, l, &inp, place, ctx, ec, rv)->Some_0;
                    lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, lhs_r, lval);
                    match rhs_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, rval);
                        },
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.arena_region);
                    let slot = (ec.iter % ec.stages) as int;
                    lemma_mod_bound(ec.iter as int, ec.stages as int);
                    match res {
                        SymU32::SmemSwzAddr {
                            tile_off,
                            row_kind,
                            row_bytes,
                            col_off,
                            swizzle,
                            ..
                        } => {
                            let off = row_kind.eval_row(ctx) * (row_bytes as int)
                                + row_kind.eval_col_base(ctx) + (col_off as int);
                            assert(0 <= off < 16 * (row_bytes as int) + 16 + (col_off as int))
                                by (nonlinear_arith)
                                requires
                                    0 <= row_kind.eval_row(ctx) < 16,
                                    0 <= row_kind.eval_col_base(ctx) <= 16,
                                    row_bytes > 0,
                                    off == row_kind.eval_row(ctx) * (row_bytes as int)
                                        + row_kind.eval_col_base(ctx) + (col_off as int),
                            ;
                            lemma_tma_swizzle_bound_128(off, swizzle);
                            assert(0 <= tma_swizzle_addr(off, swizzle) < off + 128);
                            if swizzle is Linear {
                                assert(tma_swizzle_addr(off, swizzle) == off);
                            }
                            assert(slot * (env.slot_stride as int) + (tile_off as int)
                                + tma_swizzle_addr(off, swizzle) < (env.ring_stages as int) * (
                            env.slot_stride as int)) by (nonlinear_arith)
                                requires
                                    0 <= slot < env.ring_stages as int,
                                    0 <= (tile_off as int) + tma_swizzle_addr(off, swizzle)
                                        < env.slot_stride as int,
                            ;
                        },
                        _ => {},
                    }
                    assert(out_v == lval + rval);
                    lemma_small_mod(out_v as nat, 4294967296nat);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Helper: step `SelpU32` with inline `pure_step_valid` proof.
pub fn step_u32_selp(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    match *inst {
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            if (dst_r.id as usize) >= st.r.len() || (pred.id as usize) >= st.p.len() {
                return None;
            }
            if !matches!(st.p[pred.id as usize], SymPred::RingWrap) {
                return None;
            }
            let av = match read_u32_sym(st, a_u32) {
                Some(x) => x,
                None => return None,
            };
            let bv = match read_u32_sym(st, b_u32) {
                Some(x) => x,
                None => return None,
            };
            let res = match (av, bv) {
                (SymU32::Const(0), SymU32::RingSlotPlus1) => SymU32::RingSlotAdv,
                (SymU32::RingParityFlip, SymU32::RingParity) => SymU32::RingParityAdv,
                (SymU32::RingParity, SymU32::RingParityFlip) => SymU32::RingEmptyParityAdv,
                _ => return None,
            };
            let mut next = st.clone_file();
            next.r.set(dst_r.id as usize, res);
            proof {
                assert forall|
                    s: OpSpec,
                    inp: InputState,
                    place: Placement,
                    ctx: ThreadContext,
                    ec: SymEvalCtx,
                    th: ThreadState,
                    iv: IdealValues,
                |
                    env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                    ) implies match spec_exec_inst(*inst, ctx, th) {
                    Ok(next_th) => match ideal_transfer(*inst, th, iv) {
                        Some(next_iv) => next_th.mem == th.mem && next_th.pc == th.pc
                            && next_iv.words == iv.words && next.agrees(
                            &s,
                            l,
                            &inp,
                            place,
                            ctx,
                            ec,
                            spec_with_pc(next_th, th.pc + 1),
                            next_iv,
                        ),
                        None => false,
                    },
                    Err(_) => false,
                } by {
                    lemma_agrees_shapes(st, &s, l, &inp, place, ctx, ec, th, iv);
                    let slot = (ec.iter % ec.stages) as int;
                    lemma_mod_bound(ec.iter as int, ec.stages as int);
                    let wrap = slot + 1 == ec.stages as int;
                    lemma_agrees_p(st, &s, l, &inp, place, ctx, ec, th, iv, pred, wrap);
                    let aval = eval_sym_u32(&s, l, &inp, place, ctx, ec, av)->Some_0;
                    let bval = eval_sym_u32(&s, l, &inp, place, ctx, ec, bv)->Some_0;
                    match a_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, aval);
                        },
                    }
                    match b_u32 {
                        U32Operand::Imm { .. } => {},
                        U32Operand::Reg { reg } => {
                            lemma_agrees_r(st, &s, l, &inp, place, ctx, ec, th, iv, reg, bval);
                        },
                    }
                    let q = (ec.iter / ec.stages) as int;
                    let stgs = ec.stages as int;
                    lemma_fundamental_div_mod(ec.iter as int, stgs);
                    if wrap {
                        assert((q + 1) * stgs == q * stgs + stgs) by (nonlinear_arith);
                        assert((ec.iter + 1) as int == (q + 1) * stgs + 0);
                        lemma_fundamental_div_mod_converse((ec.iter + 1) as int, stgs, q + 1, 0);
                        assert(((q + 1) % 2) == 1 - (q % 2));
                    } else {
                        assert((ec.iter + 1) as int == q * stgs + (slot + 1));
                        lemma_fundamental_div_mod_converse((ec.iter + 1) as int, stgs, q, slot + 1);
                    }
                    let out_v = eval_sym_u32(&s, l, &inp, place, ctx, ec, res)->Some_0;
                    let _ = placement::general_binding(l, place, env.full_region);
                    lemma_agrees_update_r(
                        st,
                        &next,
                        &s,
                        l,
                        &inp,
                        place,
                        ctx,
                        ec,
                        th,
                        iv,
                        dst_r.id,
                        out_v,
                        th.pc + 1,
                    );
                }
            }
            Some(next)
        },
        _ => None,
    }
}

/// Dispatch all 32-bit integer/bit-manipulation symbolic instructions.
pub fn step_sym_u32_alu(st: &SymRegFile, inst: &KernelInst, l: &CoreLaunch, env: &SymEnv) -> (out:
    Option<SymRegFile>)
    ensures
        out is Some ==> pure_step_valid(l, *env, *st, *inst, out->Some_0),
{
    if let Some(next) = step_u32_load_mov(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_bit(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_and(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_and_mask(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_shl_xor(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_xor(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_mul_mad(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_mad(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_add_coord(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_add_smem(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_add_bar(st, inst, l, env) {
        return Some(next);
    }
    if let Some(next) = step_u32_add_smem_swz(st, inst, l, env) {
        return Some(next);
    }
    step_u32_selp(st, inst, l, env)
}

} // verus!
