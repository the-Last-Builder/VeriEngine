//! Symbolic straight-line prologue abstract interpreter (`GridLayout`,
//! `SymU32`, `SymU64`, `PrologueEnv`, `run_prologue_exec`).
use super::dot_match::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::ThreadContext;
use verimath_model::opspec::Storage;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

pub(super) use super::prologue_exec::*;

verus! {

/// Grid-to-`(b_flat, head, i, comp)` thread mapping.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GridLayout {
    /// 1D grid `[H * S, 1, 1]`, block `[128, 1, 1]`, `B = 1`, `H = 2^h_bits`.
    Interleaved1D { h_bits: u32 },
    /// 3D grid `[S, H, B]` (`!swap_xy`) or `[H, S, B]` (`swap_xy`), block `[128, 1, 1]`.
    Factored3D { swap_xy: bool },
}

impl GridLayout {
    pub(super) open spec fn well_formed(self, view: ThreadMemView, ctx: ThreadContext) -> bool {
        match self {
            GridLayout::Interleaved1D { h_bits } => {
                &&& h_bits <= 16
                &&& view.batch_prod == 1
                &&& view.heads == pow2(h_bits as nat)
                &&& 0 <= ctx.coords.cta_x < (view.heads * view.seq_len) as int
                &&& 0 <= ctx.coords.tid_x < 128
            },
            GridLayout::Factored3D { swap_xy } => {
                &&& 0 <= ctx.coords.cta_z < view.batch_prod as int
                &&& 0 <= ctx.coords.tid_x < 128
                &&& if swap_xy {
                    0 <= ctx.coords.cta_x < view.heads as int && 0 <= ctx.coords.cta_y
                        < view.seq_len as int
                } else {
                    0 <= ctx.coords.cta_x < view.seq_len as int && 0 <= ctx.coords.cta_y
                        < view.heads as int
                }
            },
        }
    }

    pub(super) open spec fn thread_coords_tuple(self, view: ThreadMemView, ctx: ThreadContext) -> (
        int,
        int,
        int,
        int,
    ) {
        match self {
            GridLayout::Interleaved1D { .. } => (
                0,
                (ctx.coords.cta_x as int) % (view.heads as int),
                (ctx.coords.cta_x as int) / (view.heads as int),
                ctx.coords.tid_x as int,
            ),
            GridLayout::Factored3D { swap_xy } => if swap_xy {
                (
                    ctx.coords.cta_z as int,
                    ctx.coords.cta_x as int,
                    ctx.coords.cta_y as int,
                    ctx.coords.tid_x as int,
                )
            } else {
                (
                    ctx.coords.cta_z as int,
                    ctx.coords.cta_y as int,
                    ctx.coords.cta_x as int,
                    ctx.coords.tid_x as int,
                )
            },
        }
    }
}

/// Abstract symbolic value of a `.u32` register during the prologue.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SymU32 {
    Unknown,
    Const(u32),
    CtaX,
    TidX,
    Batch,
    SeqLen,
    Head,
    QueryI,
    Group,
    BatchHead,
    KvHead,
    QueryRow,
}

/// Abstract symbolic value of a `.u64` register during the prologue.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SymU64 {
    Unknown,
    QPtr,
    KPtr,
    VPtr,
    OutPtr,
    RowBytes256,
    RowBytes512,
    CompBytes2,
    CompBytes4,
    QRowPtr,
    OutRowPtr,
    OutElemPtr,
}

impl SymU32 {
    pub(super) open spec fn eval(
        self,
        view: ThreadMemView,
        layout: GridLayout,
        ctx: ThreadContext,
    ) -> int {
        let (b, h, i, comp) = layout.thread_coords_tuple(view, ctx);
        let g = h / (view.per_group as int);
        let bh = b * (view.heads as int) + h;
        let kvh = b * (view.kv_heads as int) + g;
        match self {
            SymU32::Unknown => 0,
            SymU32::Const(v) => v as int,
            SymU32::CtaX => ctx.coords.cta_x as int,
            SymU32::TidX => comp,
            SymU32::Batch => b,
            SymU32::SeqLen => view.seq_len as int,
            SymU32::Head => h,
            SymU32::QueryI => i,
            SymU32::Group => g,
            SymU32::BatchHead => bh,
            SymU32::KvHead => kvh,
            SymU32::QueryRow => bh * (view.seq_len as int) + i,
        }
    }
}

impl SymU64 {
    pub(super) open spec fn eval(
        self,
        view: ThreadMemView,
        layout: GridLayout,
        ctx: ThreadContext,
    ) -> int {
        let (b, h, i, comp) = layout.thread_coords_tuple(view, ctx);
        let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
        let out_w = element::width(view.out_dtype) as int;
        match self {
            SymU64::Unknown => 0,
            SymU64::QPtr => view.q_base,
            SymU64::KPtr => view.k_base,
            SymU64::VPtr => view.v_base,
            SymU64::OutPtr => view.out_base,
            SymU64::RowBytes256 => q_row * 256,
            SymU64::RowBytes512 => q_row * 512,
            SymU64::CompBytes2 => comp * 2,
            SymU64::CompBytes4 => comp * 4,
            SymU64::QRowPtr => view.q_base + 2 * (q_row * 128),
            SymU64::OutRowPtr => view.out_base + out_w * (q_row * 128),
            SymU64::OutElemPtr => view.out_base + out_w * (q_row * 128 + comp),
        }
    }
}

/// Static parameters needed by the prologue abstract interpreter.
#[derive(Clone, Copy)]
pub struct PrologueEnv {
    pub layout: GridLayout,
    pub q_param: u32,
    pub k_param: u32,
    pub v_param: u32,
    pub out_param: u32,
    pub seq_param: Option<u32>,
    pub seq_const: Option<u32>,
    pub heads: u32,
    pub kv_heads: u32,
    pub per_group: u32,
    pub g_shift: u32,
    pub batch_is_one: bool,
    pub out_dtype: Storage,
}

impl PrologueEnv {
    pub(super) open spec fn matches_view(self, view: ThreadMemView, ctx: ThreadContext) -> bool {
        &&& self.layout.well_formed(view, ctx)
        &&& self.heads as nat == view.heads
        &&& self.kv_heads as nat == view.kv_heads
        &&& self.per_group as nat == view.per_group
        &&& self.g_shift <= 16 && pow2(self.g_shift as nat) == view.per_group
        &&& (self.batch_is_one ==> view.batch_prod == 1)
        &&& self.out_dtype == view.out_dtype
        &&& ctx.params_u64.dom().contains(self.q_param) && ctx.params_u64[self.q_param] as int
            == view.q_base
        &&& ctx.params_u64.dom().contains(self.k_param) && ctx.params_u64[self.k_param] as int
            == view.k_base
        &&& ctx.params_u64.dom().contains(self.v_param) && ctx.params_u64[self.v_param] as int
            == view.v_base
        &&& ctx.params_u64.dom().contains(self.out_param) && ctx.params_u64[self.out_param] as int
            == view.out_base
        &&& match self.seq_param {
            Some(pid) => ctx.params_u32.dom().contains(pid) && ctx.params_u32[pid] as int
                == view.seq_len as int,
            None => true,
        }
        &&& match self.seq_const {
            Some(sc) => sc as nat == view.seq_len,
            None => true,
        }
    }
}

pub(super) open spec fn sym_is_seq_len(env: PrologueEnv, v: SymU32) -> bool {
    v == SymU32::SeqLen || match (env.seq_const, v) {
        (Some(sc), SymU32::Const(c)) => sc == c,
        _ => false,
    }
}

pub(super) fn check_sym_is_seq_len(env: &PrologueEnv, v: SymU32) -> (ok: bool)
    ensures
        ok == sym_is_seq_len(*env, v),
{
    match (v, env.seq_const) {
        (SymU32::SeqLen, _) => true,
        (SymU32::Const(c), Some(sc)) => c == sc,
        _ => false,
    }
}

pub(super) open spec fn sym_is_kv_head(env: PrologueEnv, v: SymU32) -> bool {
    v == SymU32::KvHead || (env.batch_is_one && (v == SymU32::Group || (env.per_group == 1 && v
        == SymU32::Head)))
}

pub(super) fn check_sym_is_kv_head(env: &PrologueEnv, v: SymU32) -> (ok: bool)
    ensures
        ok == sym_is_kv_head(*env, v),
{
    matches!(v, SymU32::KvHead) || (env.batch_is_one && (matches!(v, SymU32::Group) || (
    env.per_group == 1 && matches!(v, SymU32::Head))))
}

/// Abstract state of `.u32` and `.u64` registers after prefix `0..pc`.
pub struct SymRegs {
    pub r: Vec<SymU32>,
    pub rd: Vec<SymU64>,
}

pub(super) open spec fn sym_r_get(r: Seq<SymU32>, id: u32) -> SymU32 {
    if (id as int) < r.len() {
        r[id as int]
    } else {
        SymU32::Unknown
    }
}

pub(super) open spec fn sym_rd_get(rd: Seq<SymU64>, id: u32) -> SymU64 {
    if (id as int) < rd.len() {
        rd[id as int]
    } else {
        SymU64::Unknown
    }
}

pub(super) open spec fn sym_step_spec(
    env: PrologueEnv,
    inst: KernelInst,
    r: Seq<SymU32>,
    rd: Seq<SymU64>,
) -> Option<(Seq<SymU32>, Seq<SymU64>)> {
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            if (dst_rd.id as int) >= rd.len() {
                None
            } else {
                let v = if param_id == env.q_param {
                    SymU64::QPtr
                } else if param_id == env.k_param {
                    SymU64::KPtr
                } else if param_id == env.v_param {
                    SymU64::VPtr
                } else if param_id == env.out_param {
                    SymU64::OutPtr
                } else {
                    SymU64::Unknown
                };
                if v == SymU64::Unknown {
                    None
                } else {
                    Some((r, rd.update(dst_rd.id as int, v)))
                }
            }
        },
        KernelInst::LoadParamU32 { dst_r, param_id } => {
            if (dst_r.id as int) >= r.len() || env.seq_param != Some(param_id) {
                None
            } else {
                Some((r.update(dst_r.id as int, SymU32::SeqLen), rd))
            }
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            if (dst_r.id as int) >= r.len() {
                None
            } else {
                let v = match (reg, env.layout) {
                    (SpecialReg::TidX, _) => SymU32::TidX,
                    (SpecialReg::CtaIdX, GridLayout::Interleaved1D { h_bits }) => if h_bits == 0 {
                        SymU32::QueryI
                    } else {
                        SymU32::CtaX
                    },
                    (SpecialReg::CtaIdX, GridLayout::Factored3D { swap_xy }) => if swap_xy {
                        SymU32::Head
                    } else {
                        SymU32::QueryI
                    },
                    (SpecialReg::CtaIdY, GridLayout::Factored3D { swap_xy }) => if swap_xy {
                        SymU32::QueryI
                    } else {
                        SymU32::Head
                    },
                    (SpecialReg::CtaIdZ, GridLayout::Factored3D { .. }) => SymU32::Batch,
                    _ => SymU32::Unknown,
                };
                if v == SymU32::Unknown {
                    None
                } else {
                    Some((r.update(dst_r.id as int, v), rd))
                }
            }
        },
        KernelInst::MovU32 { dst_r, src_u32 } => {
            if (dst_r.id as int) >= r.len() {
                None
            } else {
                let v = match src_u32 {
                    U32Operand::Imm { val } => SymU32::Const(val),
                    U32Operand::Reg { reg } => if (reg.id as int) < r.len() {
                        sym_r_get(r, reg.id)
                    } else {
                        SymU32::Unknown
                    },
                };
                if v == SymU32::Unknown {
                    None
                } else {
                    Some((r.update(dst_r.id as int, v), rd))
                }
            }
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            if (dst_r.id as int) >= r.len() || (src_r.id as int) >= r.len() {
                None
            } else {
                match env.layout {
                    GridLayout::Interleaved1D { h_bits } if h_bits > 0 && h_bits <= 16 && sym_r_get(
                        r,
                        src_r.id,
                    ) == SymU32::CtaX && mask as int == pow2(h_bits as nat) as int - 1 => Some(
                        (r.update(dst_r.id as int, SymU32::Head), rd),
                    ),
                    _ => None,
                }
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            if (dst_r.id as int) >= r.len() || (src_r.id as int) >= r.len() {
                None
            } else {
                let sv = sym_r_get(r, src_r.id);
                let out_v = match env.layout {
                    GridLayout::Interleaved1D { h_bits } if sv == SymU32::CtaX && shift
                        == h_bits => SymU32::QueryI,
                    _ => if sv == SymU32::Head && shift == env.g_shift {
                        SymU32::Group
                    } else {
                        SymU32::Unknown
                    },
                };
                if out_v == SymU32::Unknown {
                    None
                } else {
                    Some((r.update(dst_r.id as int, out_v), rd))
                }
            }
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            if (dst_r.id as int) >= r.len() || (a_r.id as int) >= r.len() || (c_r.id as int)
                >= r.len() {
                None
            } else {
                let av = sym_r_get(r, a_r.id);
                let cv = sym_r_get(r, c_r.id);
                let b_is_seq = match b_u32 {
                    U32Operand::Imm { val } => env.seq_const == Some(val),
                    U32Operand::Reg { reg } => (reg.id as int) < r.len() && sym_is_seq_len(
                        env,
                        sym_r_get(r, reg.id),
                    ),
                };
                let b_is_h = match b_u32 {
                    U32Operand::Imm { val } => val == env.heads,
                    U32Operand::Reg { reg } => (reg.id as int) < r.len() && sym_r_get(r, reg.id)
                        == SymU32::Const(env.heads),
                };
                let b_is_kv = match b_u32 {
                    U32Operand::Imm { val } => val == env.kv_heads,
                    U32Operand::Reg { reg } => (reg.id as int) < r.len() && sym_r_get(r, reg.id)
                        == SymU32::Const(env.kv_heads),
                };
                let out_v = if av == SymU32::Batch && b_is_h && cv == SymU32::Head {
                    SymU32::BatchHead
                } else if av == SymU32::Batch && b_is_kv && (cv == SymU32::Group || (env.per_group
                    == 1 && cv == SymU32::Head)) {
                    SymU32::KvHead
                } else if (av == SymU32::BatchHead || (env.batch_is_one && av == SymU32::Head))
                    && b_is_seq && cv == SymU32::QueryI {
                    SymU32::QueryRow
                } else {
                    SymU32::Unknown
                };
                if out_v == SymU32::Unknown {
                    None
                } else {
                    Some((r.update(dst_r.id as int, out_v), rd))
                }
            }
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            if (dst_rd.id as int) >= rd.len() || (lhs_r.id as int) >= r.len() {
                None
            } else {
                let lv = sym_r_get(r, lhs_r.id);
                let out_v = if lv == SymU32::QueryRow && val == 256 {
                    SymU64::RowBytes256
                } else if lv == SymU32::QueryRow && val == 512 {
                    SymU64::RowBytes512
                } else if lv == SymU32::TidX && val == 2 {
                    SymU64::CompBytes2
                } else if lv == SymU32::TidX && val == 4 {
                    SymU64::CompBytes4
                } else {
                    SymU64::Unknown
                };
                if out_v == SymU64::Unknown {
                    None
                } else {
                    Some((r, rd.update(dst_rd.id as int, out_v)))
                }
            }
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            if (dst_rd.id as int) >= rd.len() || (lhs_rd.id as int) >= rd.len() || (
            rhs_rd.id as int) >= rd.len() {
                None
            } else {
                let lv = sym_rd_get(rd, lhs_rd.id);
                let rv = sym_rd_get(rd, rhs_rd.id);
                let out_v = if (lv == SymU64::QPtr && rv == SymU64::RowBytes256) || (rv
                    == SymU64::QPtr && lv == SymU64::RowBytes256) {
                    SymU64::QRowPtr
                } else if env.out_dtype is Bf16 && ((lv == SymU64::OutPtr && rv
                    == SymU64::RowBytes256) || (rv == SymU64::OutPtr && lv
                    == SymU64::RowBytes256)) {
                    SymU64::OutRowPtr
                } else if env.out_dtype is F32 && ((lv == SymU64::OutPtr && rv
                    == SymU64::RowBytes512) || (rv == SymU64::OutPtr && lv
                    == SymU64::RowBytes512)) {
                    SymU64::OutRowPtr
                } else if env.out_dtype is Bf16 && ((lv == SymU64::OutRowPtr && rv
                    == SymU64::CompBytes2) || (rv == SymU64::OutRowPtr && lv
                    == SymU64::CompBytes2)) {
                    SymU64::OutElemPtr
                } else if env.out_dtype is F32 && ((lv == SymU64::OutRowPtr && rv
                    == SymU64::CompBytes4) || (rv == SymU64::OutRowPtr && lv
                    == SymU64::CompBytes4)) {
                    SymU64::OutElemPtr
                } else {
                    SymU64::Unknown
                };
                if out_v == SymU64::Unknown {
                    None
                } else {
                    Some((r, rd.update(dst_rd.id as int, out_v)))
                }
            }
        },
        _ => None,
    }
}

pub(super) open spec fn sym_run_spec(
    env: PrologueEnv,
    lines: Seq<FlatPtxLine>,
    end_pc: nat,
    r_len: nat,
    rd_len: nat,
) -> Option<(Seq<SymU32>, Seq<SymU64>)>
    decreases end_pc,
{
    if end_pc == 0 {
        Some(
            (
                Seq::new(r_len, |_i: int| SymU32::Unknown),
                Seq::new(rd_len, |_i: int| SymU64::Unknown),
            ),
        )
    } else if end_pc > lines.len() {
        None
    } else {
        match sym_run_spec(env, lines, (end_pc - 1) as nat, r_len, rd_len) {
            None => None,
            Some((r, rd)) => match lines[(end_pc - 1) as int] {
                FlatPtxLine::Inst { inst } => sym_step_spec(env, inst, r, rd),
                _ => None,
            },
        }
    }
}

} // verus!
