//! Executable symbolic abstract interpreter for straight-line prologues.
use super::prologue_sym::*;
use verikernel_model::ir::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) fn sym_u32_eq(a: SymU32, b: SymU32) -> (ok: bool)
    ensures
        ok <==> a == b,
{
    match (a, b) {
        (SymU32::Unknown, SymU32::Unknown)
        | (SymU32::TidX, SymU32::TidX)
        | (SymU32::CtaX, SymU32::CtaX)
        | (SymU32::Batch, SymU32::Batch)
        | (SymU32::Head, SymU32::Head)
        | (SymU32::QueryI, SymU32::QueryI)
        | (SymU32::Group, SymU32::Group)
        | (SymU32::BatchHead, SymU32::BatchHead)
        | (SymU32::KvHead, SymU32::KvHead)
        | (SymU32::QueryRow, SymU32::QueryRow)
        | (SymU32::SeqLen, SymU32::SeqLen) => true,
        (SymU32::Const(x), SymU32::Const(y)) => x == y,
        _ => false,
    }
}

pub(super) fn sym_u64_eq(a: SymU64, b: SymU64) -> (ok: bool)
    ensures
        ok <==> a == b,
{
    matches!(
        (a, b),
        (SymU64::Unknown, SymU64::Unknown)
            | (SymU64::QPtr, SymU64::QPtr)
            | (SymU64::KPtr, SymU64::KPtr)
            | (SymU64::VPtr, SymU64::VPtr)
            | (SymU64::OutPtr, SymU64::OutPtr)
            | (SymU64::RowBytes256, SymU64::RowBytes256)
            | (SymU64::RowBytes512, SymU64::RowBytes512)
            | (SymU64::CompBytes2, SymU64::CompBytes2)
            | (SymU64::CompBytes4, SymU64::CompBytes4)
            | (SymU64::QRowPtr, SymU64::QRowPtr)
            | (SymU64::OutRowPtr, SymU64::OutRowPtr)
            | (SymU64::OutElemPtr, SymU64::OutElemPtr)
    )
}

pub(super) fn pow2_u32_exec(b: u32) -> (out: u32)
    requires
        b <= 16,
    ensures
        out as nat == pow2(b as nat),
{
    let mut res: u32 = 1;
    let mut i: u32 = 0;
    proof {
        lemma2_to64();
    }
    while i < b
        invariant
            i <= b <= 16,
            res as nat == pow2(i as nat),
            res <= 65536,
        decreases b - i,
    {
        proof {
            lemma_pow2_unfold((i + 1) as nat);
            lemma2_to64();
            lemma_pow2_strictly_increases((i + 1) as nat, 17);
        }
        res = res * 2;
        i += 1;
    }
    res
}

fn step_sym_exec(
    env: &PrologueEnv,
    inst: &KernelInst,
    mut r: Vec<SymU32>,
    mut rd: Vec<SymU64>,
) -> (out: Option<(Vec<SymU32>, Vec<SymU64>)>)
    ensures
        out is Some ==> sym_step_spec(*env, *inst, r@, rd@) == Some(
            (out->Some_0.0@, out->Some_0.1@),
        ),
{
    match *inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let idx = dst_rd.id as usize;
            if idx >= rd.len() {
                return None;
            }
            let v = if param_id == env.q_param {
                SymU64::QPtr
            } else if param_id == env.k_param {
                SymU64::KPtr
            } else if param_id == env.v_param {
                SymU64::VPtr
            } else if param_id == env.out_param {
                SymU64::OutPtr
            } else {
                return None;
            };
            rd.set(idx, v);
            Some((r, rd))
        },
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            let idx = dst_r.id as usize;
            if idx >= r.len() || env.seq_param != Some(param_id) {
                return None;
            }
            r.set(idx, SymU32::SeqLen);
            Some((r, rd))
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            let idx = dst_r.id as usize;
            if idx >= r.len() {
                return None;
            }
            let v = match (reg, env.layout) {
                (SpecialReg::TidX, _) => SymU32::TidX,
                (SpecialReg::CtaIdX, GridLayout::Interleaved1D { h_bits }) => {
                    if h_bits == 0 {
                        SymU32::QueryI
                    } else {
                        SymU32::CtaX
                    }
                },
                (SpecialReg::CtaIdX, GridLayout::Factored3D { swap_xy }) => {
                    if swap_xy {
                        SymU32::Head
                    } else {
                        SymU32::QueryI
                    }
                },
                (SpecialReg::CtaIdY, GridLayout::Factored3D { swap_xy }) => {
                    if swap_xy {
                        SymU32::QueryI
                    } else {
                        SymU32::Head
                    }
                },
                (SpecialReg::CtaIdZ, GridLayout::Factored3D { .. }) => SymU32::Batch,
                _ => return None,
            };
            r.set(idx, v);
            Some((r, rd))
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            let idx = dst_r.id as usize;
            if idx >= r.len() {
                return None;
            }
            let v = match src_u32 {
                U32Operand::Imm { val } => SymU32::Const(val),
                U32Operand::Reg { reg } => {
                    let si = reg.id as usize;
                    if si >= r.len() {
                        return None;
                    }
                    let sv = r[si];
                    if matches!(sv, SymU32::Unknown) {
                        return None;
                    }
                    sv
                },
            };
            r.set(idx, v);
            Some((r, rd))
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let di = dst_r.id as usize;
            let si = src_r.id as usize;
            if di >= r.len() || si >= r.len() {
                return None;
            }
            match env.layout {
                GridLayout::Interleaved1D { h_bits } if h_bits > 0 && h_bits <= 16 => {
                    let p = pow2_u32_exec(h_bits);
                    proof {
                        lemma_pow2_pos(h_bits as nat);
                    }
                    if matches!(r[si], SymU32::CtaX) && mask == p - 1 {
                        r.set(di, SymU32::Head);
                        Some((r, rd))
                    } else {
                        None
                    }
                },
                _ => None,
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let di = dst_r.id as usize;
            let si = src_r.id as usize;
            if di >= r.len() || si >= r.len() {
                return None;
            }
            let sv = r[si];
            let out_v = match env.layout {
                GridLayout::Interleaved1D { h_bits } if matches!(sv, SymU32::CtaX) && shift
                    == h_bits => SymU32::QueryI,
                _ => {
                    if matches!(sv, SymU32::Head) && shift == env.g_shift {
                        SymU32::Group
                    } else {
                        return None;
                    }
                },
            };
            r.set(di, out_v);
            Some((r, rd))
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            let di = dst_r.id as usize;
            let ai = a_r.id as usize;
            let ci = c_r.id as usize;
            if di >= r.len() || ai >= r.len() || ci >= r.len() {
                return None;
            }
            let av = r[ai];
            let cv = r[ci];
            let b_is_seq = match b_u32 {
                U32Operand::Imm { val } => env.seq_const == Some(val),
                U32Operand::Reg { reg } => (reg.id as usize) < r.len() && check_sym_is_seq_len(
                    env,
                    r[reg.id as usize],
                ),
            };
            let b_is_h = match b_u32 {
                U32Operand::Imm { val } => val == env.heads,
                U32Operand::Reg { reg } => (reg.id as usize) < r.len() && sym_u32_eq(
                    r[reg.id as usize],
                    SymU32::Const(env.heads),
                ),
            };
            let b_is_kv = match b_u32 {
                U32Operand::Imm { val } => val == env.kv_heads,
                U32Operand::Reg { reg } => (reg.id as usize) < r.len() && sym_u32_eq(
                    r[reg.id as usize],
                    SymU32::Const(env.kv_heads),
                ),
            };
            let out_v = if matches!(av, SymU32::Batch) && b_is_h && matches!(cv, SymU32::Head) {
                SymU32::BatchHead
            } else if matches!(av, SymU32::Batch) && b_is_kv && (matches!(cv, SymU32::Group) || (
            env.per_group == 1 && matches!(cv, SymU32::Head))) {
                SymU32::KvHead
            } else if (matches!(av, SymU32::BatchHead) || (env.batch_is_one
                && matches!(
                av,
                SymU32::Head
            )))
                && b_is_seq && matches!(cv, SymU32::QueryI) {
                SymU32::QueryRow
            } else {
                return None;
            };
            r.set(di, out_v);
            Some((r, rd))
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let di = dst_rd.id as usize;
            let li = lhs_r.id as usize;
            if di >= rd.len() || li >= r.len() {
                return None;
            }
            let lv = r[li];
            let out_v = if matches!(lv, SymU32::QueryRow) && val == 256 {
                SymU64::RowBytes256
            } else if matches!(lv, SymU32::QueryRow) && val == 512 {
                SymU64::RowBytes512
            } else if matches!(lv, SymU32::TidX) && val == 2 {
                SymU64::CompBytes2
            } else if matches!(lv, SymU32::TidX) && val == 4 {
                SymU64::CompBytes4
            } else {
                return None;
            };
            rd.set(di, out_v);
            Some((r, rd))
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let di = dst_rd.id as usize;
            let li = lhs_rd.id as usize;
            let ri = rhs_rd.id as usize;
            if di >= rd.len() || li >= rd.len() || ri >= rd.len() {
                return None;
            }
            let lv = rd[li];
            let rv = rd[ri];
            let out_v = if (matches!(lv, SymU64::QPtr) && matches!(rv, SymU64::RowBytes256)) || (
            matches!(rv, SymU64::QPtr) && matches!(lv, SymU64::RowBytes256)) {
                SymU64::QRowPtr
            } else if (matches!(env.out_dtype, Storage::Bf16) && ((matches!(lv, SymU64::OutPtr)
                && matches!(rv, SymU64::RowBytes256)) || (matches!(rv, SymU64::OutPtr)
                && matches!(lv, SymU64::RowBytes256)))) || (matches!(env.out_dtype, Storage::F32)
                && ((matches!(lv, SymU64::OutPtr) && matches!(rv, SymU64::RowBytes512)) || (
            matches!(rv, SymU64::OutPtr) && matches!(lv, SymU64::RowBytes512)))) {
                SymU64::OutRowPtr
            } else if (matches!(env.out_dtype, Storage::Bf16) && ((matches!(lv, SymU64::OutRowPtr)
                && matches!(rv, SymU64::CompBytes2)) || (matches!(rv, SymU64::OutRowPtr)
                && matches!(lv, SymU64::CompBytes2)))) || (matches!(env.out_dtype, Storage::F32)
                && ((matches!(lv, SymU64::OutRowPtr) && matches!(rv, SymU64::CompBytes4)) || (
            matches!(rv, SymU64::OutRowPtr) && matches!(lv, SymU64::CompBytes4)))) {
                SymU64::OutElemPtr
            } else {
                return None;
            };
            rd.set(di, out_v);
            Some((r, rd))
        },
        _ => None,
    }
}

/// Run the prologue abstract interpreter over `lines[0..end_pc]`.
pub(super) fn run_prologue_exec(
    env: &PrologueEnv,
    lines: &Vec<FlatPtxLine>,
    end_pc: usize,
    r_len: usize,
    rd_len: usize,
) -> (out: Option<SymRegs>)
    ensures
        out is Some ==> {
            let sr = out->Some_0;
            &&& end_pc <= lines@.len()
            &&& sr.r@.len() == r_len && sr.rd@.len() == rd_len
            &&& sym_run_spec(*env, lines@, end_pc as nat, r_len as nat, rd_len as nat) == Some(
                (sr.r@, sr.rd@),
            )
        },
{
    if end_pc > lines.len() {
        return None;
    }
    let mut r: Vec<SymU32> = Vec::with_capacity(r_len);
    let mut i: usize = 0;
    while i < r_len
        invariant
            i <= r_len,
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> r@[k] == SymU32::Unknown,
        decreases r_len - i,
    {
        r.push(SymU32::Unknown);
        i += 1;
    }
    let mut rd: Vec<SymU64> = Vec::with_capacity(rd_len);
    let mut j: usize = 0;
    while j < rd_len
        invariant
            j <= rd_len,
            rd@.len() == j,
            forall|k: int| 0 <= k < j ==> rd@[k] == SymU64::Unknown,
        decreases rd_len - j,
    {
        rd.push(SymU64::Unknown);
        j += 1;
    }
    proof {
        assert(r@ =~= Seq::new(r_len as nat, |_k: int| SymU32::Unknown));
        assert(rd@ =~= Seq::new(rd_len as nat, |_k: int| SymU64::Unknown));
    }
    let mut pc: usize = 0;
    while pc < end_pc
        invariant
            pc <= end_pc <= lines@.len(),
            r@.len() == r_len && rd@.len() == rd_len,
            sym_run_spec(*env, lines@, pc as nat, r_len as nat, rd_len as nat) == Some((r@, rd@)),
        decreases end_pc - pc,
    {
        let FlatPtxLine::Inst { ref inst } = lines[pc] else {
            return None;
        };
        let (r_next, rd_next) = step_sym_exec(env, inst, r, rd)?;
        r = r_next;
        rd = rd_next;
        pc += 1;
    }
    Some(SymRegs { r, rd })
}

} // verus!
