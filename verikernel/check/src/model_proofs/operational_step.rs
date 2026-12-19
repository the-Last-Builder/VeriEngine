//! Operational register-commit, store-shape, and step well-formedness lemmas.
use crate::model_proofs::operational_bounds::*;
use crate::model_proofs::operational_state::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::launch::TargetArch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

// Prove the new invariant at an arbitrary lookup in the updated sequence.
// At idx use the computed value's bound; everywhere else rewrite to seq[i]
// so the old invariant applies. No other slot must be initialized.
pub(crate) proof fn lemma_opt_seq_bounded_update(
    seq: Seq<Option<int>>,
    idx: int,
    val: int,
    bound: int,
)
    requires
        spec_opt_seq_bounded(seq, bound),
        0 <= idx < seq.len(),
        0 <= val < bound,
    ensures
        spec_opt_seq_bounded(seq.update(idx, Some(val)), bound),
{
    broadcast use vstd::seq::group_seq_lemmas;

    assert(seq.update(idx, Some(val)).len() == seq.len());
    assert(seq.update(idx, Some(val))[idx] == Some(val));
    assert forall|i: int|
        0 <= i < seq.update(idx, Some(val)).len() implies match #[trigger] seq.update(
        idx,
        Some(val),
    )[i] {
        Some(v) => 0 <= v && v < bound,
        None => true,
    } by {
        if i == idx {
            assert(seq.update(idx, Some(val))[i] == Some(val));
        } else {
            assert(seq.update(idx, Some(val))[i] == seq[i]);
        }
    }
}

pub(crate) proof fn lemma_commit_r_preserves_shape(
    s: ThreadState,
    dst: Reg32,
    computed: Result<int, StepFault>,
)
    requires
        spec_state_well_formed(s),
        spec_result_int_in_range(computed, 4294967296),
    ensures
        match spec_commit_r(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.r.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_r(s, dst.id, v);
                lemma_opt_seq_bounded_update(s.r, dst.id as int, v, 4294967296);
            },
            Err(_) => {},
        }
    }
}

pub(crate) proof fn lemma_commit_rd_preserves_shape(
    s: ThreadState,
    dst: Reg64,
    computed: Result<int, StepFault>,
)
    requires
        spec_state_well_formed(s),
        spec_result_int_in_range(computed, 18446744073709551616),
    ensures
        match spec_commit_rd(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.rd.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_rd(s, dst.id, v);
                lemma_opt_seq_bounded_update(s.rd, dst.id as int, v, 18446744073709551616);
            },
            Err(_) => {},
        }
    }
}

pub(crate) proof fn lemma_commit_f_preserves_shape(
    s: ThreadState,
    dst: RegF32,
    computed: Result<int, StepFault>,
)
    requires
        spec_state_well_formed(s),
        spec_result_int_in_range(computed, 4294967296),
    ensures
        match spec_commit_f(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.f.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_f(s, dst.id, v);
                lemma_opt_seq_bounded_update(s.f, dst.id as int, v, 4294967296);
            },
            Err(_) => {},
        }
    }
}

pub(crate) proof fn lemma_commit_p_preserves_shape(
    s: ThreadState,
    dst: Pred,
    computed: Result<bool, StepFault>,
)
    requires
        spec_state_well_formed(s),
    ensures
        match spec_commit_p(s, dst, computed) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    broadcast use vstd::seq::group_seq_lemmas;

    if (dst.id as nat) < s.p.len() {
        match computed {
            Ok(v) => {
                let t = spec_set_p(s, dst.id, v);
                assert(t.p.len() == s.p.len());
                assert(t.p.update(dst.id as int, Some(v)).len() == s.p.len());
            },
            Err(_) => {},
        }
    }
}

pub(crate) proof fn lemma_store_u32_le_wf(mem: Map<int, int>, addr: int, word: int)
    requires
        spec_mem_well_formed(mem),
        0 <= addr && addr + 4 <= 18446744073709551616,
    ensures
        spec_mem_well_formed(spec_store_u32_le(mem, addr, word)),
{
    broadcast use vstd::map::group_map_lemmas;

    vstd::arithmetic::div_mod::lemma_mod_bound(word, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 256, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 65536, 256);
    vstd::arithmetic::div_mod::lemma_mod_bound(word / 16777216, 256);
    let m0 = mem.insert(addr, word % 256);
    let m1 = m0.insert(addr + 1, (word / 256) % 256);
    let m2 = m1.insert(addr + 2, (word / 65536) % 256);
    let m3 = m2.insert(addr + 3, (word / 16777216) % 256);
    // Work backward from the final domain: each new key gets a bounded byte
    // from its insertion, and every other key must already occur in mem. The
    // address premise covers all four keys, including a newly added last byte.
    assert forall|k: int| #[trigger] m3.dom().contains(k) implies 0 <= k && k < 18446744073709551616
        && 0 <= m3[k] && m3[k] < 256 by {
        if k == addr + 3 {
            assert(m3.dom().contains(k));
            assert(m3[k] == (word / 16777216) % 256);
        } else if k == addr + 2 {
            assert(m2.dom().contains(k));
            assert(m3[k] == m2[k]);
        } else if k == addr + 1 {
            assert(m1.dom().contains(k));
            assert(m2.dom().contains(k));
            assert(m3[k] == m1[k]);
        } else if k == addr {
            assert(m0.dom().contains(k));
            assert(m1.dom().contains(k));
            assert(m2.dom().contains(k));
            assert(m3[k] == m0[k]);
        } else {
            assert(mem.dom().contains(k));
        }
    }
}

pub(crate) proof fn lemma_store_global_f32_preserves_shape(
    s: ThreadState,
    addr_rd: Reg64,
    val_f: RegF32,
)
    requires
        spec_state_well_formed(s),
    ensures
        match spec_store_global_f32(s, addr_rd, val_f) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    match spec_current_rd(s, addr_rd) {
        Err(_) => {},
        Ok(addr) => {
            if addr < 0 || addr > 18446744073709551616 - 4 {
            } else if addr % 4 != 0 {
            } else {
                lemma_current_f_bounded(s, val_f);
                match spec_current_f(s, val_f) {
                    Err(_) => {},
                    Ok(word) => {
                        lemma_store_u32_le_wf(s.mem, addr, word);
                    },
                }
            }
        },
    }
}

// Read each register case in two parts: bound the successful evaluation,
// then apply the bank's commit lemma. Empty error cases are intentional:
// Err carries no replacement state. spec_step later pairs it with the old one.
/// Executing any instruction from a well-formed state either faults or preserves state
/// well-formedness, register lengths, and `pc`.
pub proof fn lemma_exec_inst_result_well_formed(
    inst: KernelInst,
    ctx: ThreadContext,
    s: ThreadState,
)
    requires
        spec_state_well_formed(s),
    ensures
        match spec_exec_inst(inst, ctx, s) {
            Ok(t) => spec_state_well_formed(t) && spec_same_register_shape(s, t) && t.pc == s.pc,
            Err(_) => true,
        },
{
    match inst {
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            if ctx.params_u32.dom().contains(param_id) {
                assert(0 <= (ctx.params_u32[param_id] as int));
                assert((ctx.params_u32[param_id] as int) < 4294967296);
            }
            lemma_commit_r_preserves_shape(
                s,
                dst_r,
                if ctx.params_u32.dom().contains(param_id) {
                    Ok(ctx.params_u32[param_id] as int)
                } else {
                    Err(StepFault::UnboundParam { param_id })
                },
            );
        },
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            if ctx.params_u64.dom().contains(param_id) {
                assert(0 <= (ctx.params_u64[param_id] as int));
                assert((ctx.params_u64[param_id] as int) < 18446744073709551616);
            }
            lemma_commit_rd_preserves_shape(
                s,
                dst_rd,
                if ctx.params_u64.dom().contains(param_id) {
                    Ok(ctx.params_u64[param_id] as int)
                } else {
                    Err(StepFault::UnboundParam { param_id })
                },
            );
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            lemma_read_special_bounded(ctx.coords, reg);
            lemma_commit_r_preserves_shape(s, dst_r, Ok(spec_read_special(ctx.coords, reg)));
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            lemma_read_u32_operand_bounded(src_u32, s.r);
            lemma_commit_r_preserves_shape(s, dst_r, spec_read_u32_operand(src_u32, s.r));
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            lemma_read_f32_operand_bounded(src_f32, s.f);
            lemma_commit_f_preserves_shape(s, dst_f, spec_read_f32_operand(src_f32, s.f));
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap32_bounded(a + b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_add_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap32_bounded(a - b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_sub_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap32_bounded(a * b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_mul_lo_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            lemma_current_r_bounded(s, a_r);
            lemma_read_u32_operand_bounded(b_u32, s.r);
            lemma_current_r_bounded(s, c_r);
            match spec_current_r(s, a_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(b_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => match spec_current_r(s, c_r) {
                        Err(_) => {},
                        Ok(c) => {
                            lemma_wrap32_bounded(a * b + c);
                        },
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_mad_lo_u32(s, a_r, b_u32, c_r));
        },
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_current_r_bounded(s, rhs_r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_current_r(s, rhs_r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_min_u32_bounded(a, b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_min_u32(s, lhs_r, rhs_r));
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    lemma_shl_b32_bounded(a, shift);
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_shl_b32(s, src_r, shift));
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    lemma_shr_u32_bounded(a, shift);
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_shr_u32(s, src_r, shift));
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    lemma_and_b32_bounded(a, mask);
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_and_b32(s, src_r, mask));
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_xor_b32_bounded(a, b);
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_xor_b32(s, lhs_r, rhs_u32));
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            lemma_read_u32_operand_bounded(a_u32, s.r);
            lemma_read_u32_operand_bounded(b_u32, s.r);
            match spec_current_p(s, pred) {
                Err(_) => {},
                Ok(_) => match spec_read_u32_operand(a_u32, s.r) {
                    Err(_) => {},
                    Ok(a) => match spec_read_u32_operand(b_u32, s.r) {
                        Err(_) => {},
                        Ok(b) => {
                            assert(0 <= a && a < 4294967296);
                            assert(0 <= b && b < 4294967296);
                        },
                    },
                },
            }
            lemma_commit_r_preserves_shape(s, dst_r, spec_eval_selp_u32(s, a_u32, b_u32, pred));
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            lemma_read_f32_operand_bounded(a_f32, s.f);
            lemma_current_f_bounded(s, b_f);
            match spec_current_p(s, pred) {
                Err(_) => {},
                Ok(_) => match spec_read_f32_operand(a_f32, s.f) {
                    Err(_) => {},
                    Ok(a) => match spec_current_f(s, b_f) {
                        Err(_) => {},
                        Ok(b) => {
                            assert(0 <= a && a < 4294967296);
                            assert(0 <= b && b < 4294967296);
                        },
                    },
                },
            }
            lemma_commit_f_preserves_shape(s, dst_f, spec_eval_selp_f32(s, a_f32, b_f, pred));
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            lemma_current_r_bounded(s, src_r);
            match spec_current_r(s, src_r) {
                Err(_) => {},
                Ok(a) => {
                    assert(0 <= a && a < 4294967296);
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_current_r(s, src_r));
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            lemma_current_rd_bounded(s, lhs_rd);
            lemma_current_rd_bounded(s, rhs_rd);
            match spec_current_rd(s, lhs_rd) {
                Err(_) => {},
                Ok(a) => match spec_current_rd(s, rhs_rd) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap64_bounded(a + b);
                    },
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_add_u64(s, lhs_rd, rhs_rd));
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            lemma_current_rd_bounded(s, lhs_rd);
            match spec_current_rd(s, lhs_rd) {
                Err(_) => {},
                Ok(a) => {
                    lemma_wrap64_bounded(a + imm64 as int);
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_add_u64_imm(s, lhs_rd, imm64));
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            lemma_current_rd_bounded(s, src_rd);
            if let Ok(a) = spec_current_rd(s, src_rd) {
                lemma_or_b64(a as u64, imm64);
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_or_b64_imm(s, src_rd, imm64));
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            lemma_current_r_bounded(s, lhs_r);
            lemma_read_u32_operand_bounded(rhs_u32, s.r);
            match spec_current_r(s, lhs_r) {
                Err(_) => {},
                Ok(a) => match spec_read_u32_operand(rhs_u32, s.r) {
                    Err(_) => {},
                    Ok(b) => {
                        lemma_wrap64_bounded(a * b);
                    },
                },
            }
            lemma_commit_rd_preserves_shape(s, dst_rd, spec_eval_mul_wide_u32(s, lhs_r, rhs_u32));
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            lemma_commit_p_preserves_shape(s, dst_p, spec_eval_setp_u32(s, op, lhs_r, rhs_u32));
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            lemma_current_rd_bounded(s, addr_rd);
            match spec_current_rd(s, addr_rd) {
                Err(_) => {},
                Ok(addr) => {
                    if addr < 0 || addr > 18446744073709551616 - 4 {
                    } else if addr % 4 != 0 {
                    } else {
                        match spec_first_uninit_byte(s.mem, addr, 4) {
                            Some(_) => {},
                            None => {
                                lemma_load_u32_le_bounded(s.mem, addr);
                            },
                        }
                    }
                },
            }
            lemma_commit_f_preserves_shape(s, dst_f, spec_load_global_f32(s, addr_rd));
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => {
            lemma_store_global_f32_preserves_shape(s, addr_rd, val_f);
        },
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => {
            crate::model_proofs::operational::bf16::lemma_load(ctx, s, dst_f, tmp_h, addr_rd, 0);
        },
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => {
            crate::model_proofs::operational::bf16::lemma_store_effects(
                ctx,
                s,
                addr_rd,
                tmp_h,
                val_f,
                0,
            );
        },
        _ => if let Some(dst) = scalar::spec_scalar_dst(inst) {
            // A request can be any int. It is the resolved word, not the
            // request, whose bound permits this update of the F32 bank.
            crate::model_proofs::operational::scalar::lemma_scalar_word(inst, ctx, s);
            lemma_commit_f_preserves_shape(
                ThreadState { scalar_ordinal: s.scalar_ordinal + 1, ..s },
                dst,
                scalar::spec_scalar_word(inst, ctx, s),
            );
        },
    }
}

/// Every instruction outside the supported subset faults with `UnsupportedInstruction`.
pub proof fn lemma_unsupported_inst_faults(inst: KernelInst, ctx: ThreadContext, s: ThreadState)
    requires
        !spec_supported_inst(inst),
    ensures
        spec_exec_inst(inst, ctx, s) is Err,
        match spec_exec_inst(inst, ctx, s) {
            Err(StepFault::UnsupportedInstruction) => true,
            _ => false,
        },
{
    match inst {
        KernelInst::LoadParamTensorMap { .. }
        | KernelInst::SmemBase { .. }
        | KernelInst::Ex2ApproxF32 { ftz: false, .. }
        | KernelInst::CvtRnBf16x2F32 { .. }
        | KernelInst::ShflSyncBflyF32 { .. }
        | KernelInst::LdMatrixX4B16 { .. }
        | KernelInst::StMatrixX4B16 { .. }
        | KernelInst::TmaLoadG2S { .. }
        | KernelInst::TmaStoreS2G { .. }
        | KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::BarSync
        | KernelInst::MbarrierInit { .. }
        | KernelInst::FenceMbarrierInitReleaseCluster
        | KernelInst::MbarrierArriveExpectTx { .. }
        | KernelInst::MbarrierArrive { .. }
        | KernelInst::MbarrierWaitParity { .. }
        | KernelInst::SetMaxNReg { .. }
        | KernelInst::MmaSyncBf16M16N8K16 { .. }
        | KernelInst::WgmmaFence
        | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { .. }
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => {},
        _ => {},
    }
}

// The upper bound is inclusive because fallthrough can reach lines.len().
// Branches need lookup soundness only on a hit: a miss faults without moving
// the PC. No assumption about well-scoped branches is needed for preservation.
/// One concrete step preserves state well-formedness, register lengths, and the program
/// counter bound whenever the input lies in `[0, lines.len()]`.
pub proof fn lemma_step_result_well_formed(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
)
    requires
        spec_state_well_formed(s),
        s.pc <= lines.len(),
    ensures
        match spec_step(lines, ctx, s) {
            StepOutcome::Next(t) | StepOutcome::Terminated(t) | StepOutcome::Faulted(t, _) => {
                &&& spec_state_well_formed(t)
                &&& spec_same_register_shape(s, t)
                &&& t.pc <= lines.len()
            },
        },
{
    if s.pc >= lines.len() {
    } else {
        match lines[s.pc as int] {
            FlatPtxLine::Label { .. } => {},
            FlatPtxLine::Inst { inst } => {
                lemma_exec_inst_result_well_formed(inst, ctx, s);
            },
            FlatPtxLine::Branch { target_label } => {
                match spec_find_label(lines, target_label) {
                    Some(j) => {
                        lemma_find_label_sound(lines, target_label, j);
                    },
                    None => {},
                }
            },
            FlatPtxLine::BranchIf { pred, negated, target_label } => {
                match spec_find_label(lines, target_label) {
                    Some(j) => {
                        lemma_find_label_sound(lines, target_label, j);
                    },
                    None => {},
                }
            },
            FlatPtxLine::Ret => {},
        }
    }
}

} // verus!
