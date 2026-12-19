//! Verified structural & symbolic plan for multi-stage (`S >= 2`) TMA +
//! `MbarrierRing` + `Swizzle` + tensor-core contraction pipelines (`WgmmaSs`
//! on Hopper `sm_90a` and `MmaSync` on Hopper/Blackwell `sm_90a`/`sm_120a`).
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use verikernel_model::ideal::{ideal_reg, IdealValues};
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::{spec_eval_dim_expr, CoreLaunch, DimExpr, SwizzleKind};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::guards;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Compute flavor of a multi-stage contraction pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PipelineKind {
    /// Warpgroup (`128` threads) `wgmma.mma_async.ss.bf16` (`64 x n_dim x (16*k_steps)`).
    WgmmaSs { n_dim: u32, k_steps: u32 },
    /// Single-warp (`32` threads) `ldmatrix.x4` + `mma.sync.m16n8k16` (`(16*m_panels) x (8*n_panels) x (16*k_steps)`).
    MmaSync { m_panels: u32, n_panels: u32, k_steps: u32 },
}

impl PipelineKind {
    pub open spec fn num_acc(self) -> nat {
        match self {
            PipelineKind::WgmmaSs { n_dim, .. } => (n_dim / 2) as nat,
            PipelineKind::MmaSync { m_panels, n_panels, .. } => 4nat * (m_panels as nat) * (
                n_panels as nat
            ),
        }
    }

    pub open spec fn k_steps(self) -> nat {
        match self {
            PipelineKind::WgmmaSs { k_steps, .. } | PipelineKind::MmaSync { k_steps, .. } => k_steps
                as nat,
        }
    }

    /// Intra-tile `(extra_row, extra_col)` offset for accumulator index `i` (beyond `warp*16+quad` / `pair`).
    pub open spec fn acc_offset(self, i: nat) -> (int, int) {
        match self {
            PipelineKind::WgmmaSs { .. } => {
                let r_off = 8 * (((i % 4) / 2) as int);
                let c_off = 8 * ((i / 4) as int) + ((i % 2) as int);
                (r_off, c_off)
            },
            PipelineKind::MmaSync { n_panels, .. } => {
                let panel = i / 4;
                let j = i % 4;
                let mp = (panel / (n_panels as nat)) as int;
                let np = (panel % (n_panels as nat)) as int;
                (16 * mp + 8 * ((j / 2) as int), 8 * np + ((j % 2) as int))
            },
        }
    }
}

/// One `MbarrierInit` instruction inside the leader init block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InitBarSite {
    pub pc: usize,
    pub target: MbarTarget,
    pub is_full: bool,
    pub slot: u32,
}

/// Producer-side operation inside the leader producer block (any permutation of the 3 ops).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProducerOp {
    TmaA,
    TmaB,
    ExpectTx,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProducerSite {
    pub pc: usize,
    pub op: ProducerOp,
}

/// One `LdMatrixX4B16` instruction in an `MmaSync` compute body.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MmaLoadSite {
    pub pc: usize,
    pub is_a: bool,
    pub panel: u32,
    pub ks: u32,
    pub dst_r4: [Reg32; 4],
    pub addr_r: Reg32,
}

/// One `MmaSyncBf16M16N8K16` instruction in an `MmaSync` compute body.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MmaStepSite {
    pub pc: usize,
    pub mp: u32,
    pub np: u32,
    pub ks: u32,
    pub a_load_idx: usize,
    pub b_load_idx: usize,
    pub b_half: u32,
}

/// Compute-region landmark sites for either `WgmmaSs` or `MmaSync`.
#[derive(Debug, PartialEq, Eq)]
pub enum ComputeSites {
    Wgmma {
        fence_pc: usize,
        step_pcs: Vec<usize>,
        commit_pc: usize,
        wait_pc: usize,
    },
    Mma {
        loads: Vec<MmaLoadSite>,
        steps: Vec<MmaStepSite>,
    },
}

/// One global output store site in the epilogue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OutStoreSite {
    pub pc: usize,
    pub acc_idx: u32,
    pub addr_rd: Reg64,
    pub val_f: RegF32,
}

/// Complete verified plan for a multi-stage TMA + `MbarrierRing` + tensor-core pipeline.
#[derive(Debug, PartialEq, Eq)]
pub struct PipelinePlan {
    pub cs: ContractionSpec,
    pub rl: RingLayout,
    pub env: SymEnv,
    pub err: DotLoopErrorPlan,
    pub kind: PipelineKind,
    pub acc_regs: Vec<RegF32>,
    pub init_br_pc: usize,
    pub init_sites: Vec<InitBarSite>,
    pub init_fence_pc: usize,
    pub init_join_pc: usize,
    pub barsync_pc: usize,
    pub loop_hdr_pc: usize,
    pub loop_br_pc: usize,
    pub prod_br_pc: usize,
    pub wait_empty_pc: usize,
    pub prod_sites: [ProducerSite; 3],
    pub prod_join_pc: usize,
    pub wait_full_pc: usize,
    pub compute: ComputeSites,
    pub arrive_empty_pc: usize,
    pub loop_back_pc: usize,
    pub loop_exit_pc: usize,
    pub store_sites: Vec<OutStoreSite>,
    pub ret_pc: usize,
    pub pre_loop_sym: SymRegFile,
    pub sym_at: Vec<SymRegFile>,
}

/// `SymU32` value is independent of the K-loop iteration `ec.iter`.
pub open spec fn sym_u32_iter_indep(v: SymU32) -> bool {
    match v {
        SymU32::LoopK
        | SymU32::LoopKNext
        | SymU32::RingSlot
        | SymU32::RingSlotOff8
        | SymU32::RingSlotScaled { .. }
        | SymU32::RingSlotPlus1
        | SymU32::RingSlotAdv
        | SymU32::RingParity
        | SymU32::RingParityFlip
        | SymU32::RingParityAdv
        | SymU32::RingEmptyParityAdv => false,
        SymU32::SmemAddr { slot_stride, .. }
        | SymU32::SmemSwzAddr { slot_stride, .. }
        | SymU32::GmmaShr4 { slot_stride, .. }
        | SymU32::GmmaLo14 { slot_stride, .. } => slot_stride == 0,
        _ => true,
    }
}

/// `SymU64` value is independent of `ec.iter`.
pub open spec fn sym_u64_iter_indep(v: SymU64) -> bool {
    match v {
        SymU64::GmmaWideLo14 { slot_stride, .. } | SymU64::GmmaDesc { slot_stride, .. } => {
            slot_stride == 0
        },
        _ => true,
    }
}

/// `SymPred` value is independent of `ec.iter`.
pub open spec fn sym_pred_iter_indep(v: SymPred) -> bool {
    match v {
        SymPred::LoopCond | SymPred::RingWrap => false,
        _ => true,
    }
}

/// `strong` subsumes `weak` pointwise (every non-`Unknown` entry in `weak` matches `strong`).
#[verifier::opaque]
pub open spec fn sym_subsumes(strong: SymRegFile, weak: SymRegFile) -> bool {
    &&& strong.r@.len() == weak.r@.len()
    &&& strong.rd@.len() == weak.rd@.len()
    &&& strong.p@.len() == weak.p@.len()
    &&& strong.f@.len() == weak.f@.len()
    &&& (forall|i: int|
        0 <= i < weak.r@.len() && !(#[trigger] weak.r@[i] is Unknown) ==> strong.r@[i] == weak.r@[i])
    &&& (forall|i: int|
        0 <= i < weak.rd@.len() && !(#[trigger] weak.rd@[i] is Unknown) ==> strong.rd@[i]
            == weak.rd@[i])
    &&& (forall|i: int|
        0 <= i < weak.p@.len() && !(#[trigger] weak.p@[i] is Unknown) ==> strong.p@[i] == weak.p@[i])
    &&& (forall|i: int|
        0 <= i < weak.f@.len() && !(#[trigger] weak.f@[i] is Unknown) ==> strong.f@[i] == weak.f@[i])
}

pub proof fn lemma_sym_subsumes_refl(a: SymRegFile)
    ensures
        sym_subsumes(a, a),
{
    reveal(sym_subsumes);
}

pub proof fn lemma_sym_subsumes_eq(a: SymRegFile, b: SymRegFile)
    requires
        a.r@ == b.r@ && a.rd@ == b.rd@ && a.p@ == b.p@ && a.f@ == b.f@,
    ensures
        sym_subsumes(a, b),
{
    reveal(sym_subsumes);
}

/// Loop-entry compatibility (`pre` at `iter == 0` with zero accumulators enters `hdr`).
#[verifier::opaque]
pub open spec fn sym_entry_compat(pre: SymRegFile, hdr: SymRegFile) -> bool {
    &&& pre.r@.len() == hdr.r@.len()
    &&& pre.rd@.len() == hdr.rd@.len()
    &&& pre.p@.len() == hdr.p@.len()
    &&& pre.f@.len() == hdr.f@.len()
    &&& (forall|i: int|
        0 <= i < hdr.r@.len() ==> match #[trigger] hdr.r@[i] {
            SymU32::Unknown => true,
            SymU32::LoopK | SymU32::RingSlot | SymU32::RingParity => pre.r@[i] == SymU32::Const(0)
                || pre.r@[i] == hdr.r@[i],
            SymU32::RingParityFlip => pre.r@[i] == SymU32::Const(1) || pre.r@[i] == hdr.r@[i],
            v => pre.r@[i] == v,
        })
    &&& (forall|i: int|
        0 <= i < hdr.rd@.len() && !(#[trigger] hdr.rd@[i] is Unknown) ==> pre.rd@[i] == hdr.rd@[i])
    &&& (forall|i: int|
        0 <= i < hdr.p@.len() && !(#[trigger] hdr.p@[i] is Unknown) ==> pre.p@[i] == hdr.p@[i])
    &&& (forall|i: int|
        0 <= i < hdr.f@.len() ==> match #[trigger] hdr.f@[i] {
            SymF32::Unknown => true,
            SymF32::Acc(_) => pre.f@[i] is Zero || pre.f@[i] == hdr.f@[i],
            v => pre.f@[i] == v,
        })
}

/// Loop-backedge compatibility (`back` at `iter` jumps to `hdr` at `iter + 1`).
#[verifier::opaque]
pub open spec fn sym_backedge_compat(back: SymRegFile, hdr: SymRegFile) -> bool {
    &&& back.r@.len() == hdr.r@.len()
    &&& back.rd@.len() == hdr.rd@.len()
    &&& back.p@.len() == hdr.p@.len()
    &&& back.f@.len() == hdr.f@.len()
    &&& (forall|i: int|
        0 <= i < hdr.r@.len() ==> match #[trigger] hdr.r@[i] {
            SymU32::Unknown => true,
            SymU32::LoopK => back.r@[i] is LoopKNext,
            SymU32::RingSlot => back.r@[i] is RingSlotAdv,
            SymU32::RingParity => back.r@[i] is RingParityAdv,
            SymU32::RingParityFlip => back.r@[i] is RingEmptyParityAdv,
            v => back.r@[i] == v && sym_u32_iter_indep(v),
        })
    &&& (forall|i: int|
        0 <= i < hdr.rd@.len() && !(#[trigger] hdr.rd@[i] is Unknown) ==> back.rd@[i] == hdr.rd@[i]
            && sym_u64_iter_indep(hdr.rd@[i]))
    &&& (forall|i: int|
        0 <= i < hdr.p@.len() && !(#[trigger] hdr.p@[i] is Unknown) ==> back.p@[i] == hdr.p@[i]
            && sym_pred_iter_indep(hdr.p@[i]))
    &&& (forall|i: int|
        0 <= i < hdr.f@.len() && !(#[trigger] hdr.f@[i] is Unknown) ==> back.f@[i] == hdr.f@[i])
}

/// Exact grid & divisibility contract coupling `CoreLaunch` to `ContractionSpec` and `RingLayout`.
pub open spec fn grid_matches_ring(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    rl: RingLayout,
    kind: PipelineKind,
    err: DotLoopErrorPlan,
) -> bool {
    let g_m = match rl.m_axis {
        GridAxis::X => l.grid[0],
        GridAxis::Y => l.grid[1],
        GridAxis::Z => l.grid[2],
    };
    let g_n = match rl.n_axis {
        GridAxis::X => l.grid[0],
        GridAxis::Y => l.grid[1],
        GridAxis::Z => l.grid[2],
    };
    let out_bytes: int = if cs.out_dtype is Bf16 { 2 } else { 4 };
    &&& l.block[0] == rl.num_threads && l.block[1] == 1 && l.block[2] == 1
    &&& rl.m_axis != rl.n_axis
    &&& match rl.batch_dim {
        None => {
            let unused = if rl.m_axis != GridAxis::X && rl.n_axis != GridAxis::X {
                l.grid[0]
            } else if rl.m_axis != GridAxis::Y && rl.n_axis != GridAxis::Y {
                l.grid[1]
            } else {
                l.grid[2]
            };
            unused == (DimExpr::Const { val: 1 })
        },
        Some((ba, _)) => ba != rl.m_axis && ba != rl.n_axis,
    }
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> {
            let m = cs.m_dim.eval(&inp);
            let n = cs.n_dim.eval(&inp);
            let k = cs.k_dim.eval(&inp);
            let b = match rl.batch_dim {
                None => 1int,
                Some((_, bd)) => bd.eval(&inp),
            };
            let gx = spec_eval_dim_expr(l.grid[0], inp.dims);
            let gy = spec_eval_dim_expr(l.grid[1], inp.dims);
            let gz = spec_eval_dim_expr(l.grid[2], inp.dims);
            let gm = spec_eval_dim_expr(g_m, inp.dims);
            let gn = spec_eval_dim_expr(g_n, inp.dims);
            &&& gx >= 1 && gy >= 1 && gz >= 1
            &&& m % (rl.tile_m as int) == 0 && gm * (rl.tile_m as int) == m
            &&& n % (rl.tile_n as int) == 0 && gn * (rl.tile_n as int) == n
            &&& match rl.batch_dim {
                None => true,
                Some((ba, _)) => spec_eval_dim_expr(
                    match ba {
                        GridAxis::X => l.grid[0],
                        GridAxis::Y => l.grid[1],
                        GridAxis::Z => l.grid[2],
                    },
                    inp.dims,
                ) == b,
            }
            &&& k % (rl.tile_k as int) == 0 && k >= rl.tile_k as int
            &&& k < 2147483648 && k + (rl.tile_k as int) < 4294967296
            &&& ((k / (rl.tile_k as int)) as nat) * kind.k_steps() <= err.steps_max as nat
            &&& b * m * n * out_bytes < 4294967296
        }
}

/// Number of K-loop tile iterations for `inp`.
pub open spec fn plan_num_iters(cs: &ContractionSpec, rl: RingLayout, inp: &InputState) -> nat {
    (cs.k_dim.eval(inp) / (rl.tile_k as int)) as nat
}

/// Helper: `MbarTarget` resolves to `SmemAddr { region, slot_stride, const_off }` in `sym`.
pub open spec fn mbar_target_matches(
    sym: SymRegFile,
    target: MbarTarget,
    region: u32,
    slot_stride: u32,
    const_off: u32,
) -> bool {
    match target {
        MbarTarget::AddrReg { addr } => (addr.id as int) < sym.r@.len() && sym.r@[addr.id as int]
            == (SymU32::SmemAddr { region, slot_stride, const_off }),
        MbarTarget::StaticRegion { region_id } => slot_stride == 0 && const_off == 0 && region_id
            == region,
    }
}

/// Helper: `ParityOperand` resolves to `want` (`RingParity` or `RingParityFlip`) in `sym`.
pub open spec fn parity_matches(sym: SymRegFile, par: ParityOperand, want: SymU32) -> bool {
    match par {
        ParityOperand::Reg { reg } => (reg.id as int) < sym.r@.len() && sym.r@[reg.id as int]
            == want,
        ParityOperand::Imm { .. } => false,
    }
}

/// Helper: `ComputeSites` contains `pc` as a non-pure collective landmark.
pub open spec fn is_compute_pc(c: &ComputeSites, pc: usize) -> bool {
    match c {
        ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc } => pc == *fence_pc || pc
            == *commit_pc || pc == *wait_pc || exists|i: int|
            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pc,
        ComputeSites::Mma { loads, steps } => (exists|i: int|
            0 <= i < loads@.len() && (#[trigger] loads@[i]).pc == pc) || (exists|i: int|
            0 <= i < steps@.len() && (#[trigger] steps@[i]).pc == pc),
    }
}

/// Named existential predicate for `InitBarSite` coverage (opaque to prevent Skolem loops).
#[verifier::opaque]
pub open spec fn has_init_site(sites: Seq<InitBarSite>, si: u32, is_full: bool) -> bool {
    exists|i: int|
        0 <= i < sites.len() && (#[trigger] sites[i]).slot == si && sites[i].is_full == is_full
}

/// Named existential predicate for `MmaStepSite` coverage (opaque to prevent Skolem loops).
#[verifier::opaque]
pub open spec fn has_mma_step(steps: Seq<MmaStepSite>, mp: u32, np: u32, ks: u32) -> bool {
    exists|i: int|
        0 <= i < steps.len() && (#[trigger] steps[i]).mp == mp && steps[i].np == np
            && steps[i].ks == ks
}

/// Named existential predicate for `OutStoreSite` coverage (opaque to prevent Skolem loops).
#[verifier::opaque]
pub open spec fn has_store_site(stores: Seq<OutStoreSite>, a: u32) -> bool {
    exists|i: int| 0 <= i < stores.len() && (#[trigger] stores[i]).acc_idx == a
}

/// Named predicate for `LdMatrixX4B16` symbolic `%r` register update.
pub open spec fn ldmatrix_r_slot_ok(
    sym: SymRegFile,
    next_sym: SymRegFile,
    dst_r4: [Reg32; 4],
    r: int,
) -> bool {
    if r == dst_r4[0].id as int || r == dst_r4[1].id as int || r == dst_r4[2].id as int
        || r == dst_r4[3].id as int {
        next_sym.r@[r] == SymU32::Unknown
    } else {
        next_sym.r@[r] == sym.r@[r]
    }
}

pub open spec fn line_is_mov_f32(line: FlatPtxLine) -> bool {
    match line {
        FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => true,
        _ => false,
    }
}

/// Exact `%f` slot mapping at tensor-core accumulation sites (`acc_regs[i]` holds `Acc(i)`,
/// and every other `%f` register is `Unknown`, preventing `%f` aliasing on retirement/update).
pub open spec fn f_slots_exact_acc(sym: SymRegFile, acc_regs: Seq<RegF32>) -> bool {
    &&& (forall|i: int|
        0 <= i < acc_regs.len() ==> ((#[trigger] acc_regs[i]).id as int) < sym.f@.len()
            && sym.f@[acc_regs[i].id as int] == SymF32::Acc(i as u32))
    &&& (forall|r: int|
        0 <= r < sym.f@.len() ==> match #[trigger] sym.f@[r] {
            SymF32::Unknown => true,
            SymF32::Acc(i) => (i as int) < acc_regs.len() && acc_regs[i as int].id as int == r,
            _ => false,
        })
}

/// Named predicate for `MbarrierWaitParity` symbolic `%p` register update.
pub open spec fn wait_pred_slot_ok(
    sym: SymRegFile,
    next_sym: SymRegFile,
    pred_id: u32,
    k: int,
) -> bool {
    if k == pred_id as int {
        next_sym.p@[k] == SymPred::Unknown
    } else {
        next_sym.p@[k] == sym.p@[k]
    }
}

/// Opaque liveness predicate for an `MmaStepSite`'s `%r` operand registers between
/// `a_ld.pc`/`b_ld.pc` and `st.pc` (keeps `lines[pc2]` quantifiers out of non-MMA queries).
#[verifier::opaque]
pub open spec fn mma_step_regs_live(
    lines: Seq<FlatPtxLine>,
    a_ld: MmaLoadSite,
    b_ld: MmaLoadSite,
    st: MmaStepSite,
) -> bool {
    let b_r2 = if st.b_half == 0 {
        [b_ld.dst_r4[0], b_ld.dst_r4[2]]
    } else {
        [b_ld.dst_r4[1], b_ld.dst_r4[3]]
    };
    &&& (forall|pc2: int|
        a_ld.pc < pc2 < st.pc ==> !line_writes_r(#[trigger] lines[pc2], a_ld.dst_r4[0].id)
            && !line_writes_r(lines[pc2], a_ld.dst_r4[1].id)
            && !line_writes_r(lines[pc2], a_ld.dst_r4[2].id)
            && !line_writes_r(lines[pc2], a_ld.dst_r4[3].id))
    &&& (forall|pc2: int|
        b_ld.pc < pc2 < st.pc ==> !line_writes_r(#[trigger] lines[pc2], b_r2[0].id)
            && !line_writes_r(lines[pc2], b_r2[1].id))
}

pub proof fn lemma_mma_step_regs_live_intro(
    lines: Seq<FlatPtxLine>,
    a_ld: MmaLoadSite,
    b_ld: MmaLoadSite,
    st: MmaStepSite,
)
    requires
        forall|pc2: int|
            a_ld.pc < pc2 < st.pc ==> !line_writes_r(#[trigger] lines[pc2], a_ld.dst_r4[0].id)
                && !line_writes_r(lines[pc2], a_ld.dst_r4[1].id)
                && !line_writes_r(lines[pc2], a_ld.dst_r4[2].id)
                && !line_writes_r(lines[pc2], a_ld.dst_r4[3].id),
        ({
            let b_r2 = if st.b_half == 0 {
                [b_ld.dst_r4[0], b_ld.dst_r4[2]]
            } else {
                [b_ld.dst_r4[1], b_ld.dst_r4[3]]
            };
            forall|pc2: int|
                b_ld.pc < pc2 < st.pc ==> !line_writes_r(#[trigger] lines[pc2], b_r2[0].id)
                    && !line_writes_r(lines[pc2], b_r2[1].id)
        }),
    ensures
        mma_step_regs_live(lines, a_ld, b_ld, st),
{
    reveal(mma_step_regs_live);
}

/// Named next-PC symbolic state helper (avoids `if` inside quantifier triggers).
pub open spec fn sym_next_at(
    sym_at: Seq<SymRegFile>,
    cur: SymRegFile,
    pc: usize,
    q: int,
) -> SymRegFile {
    if q + 1 == pc as int {
        cur
    } else {
        sym_at[q + 1]
    }
}

/// Opaque wrapper around `pure_step_valid` so walker loop invariants never unfold the 40-arm match.
#[verifier::opaque]
pub open spec fn pure_line_at(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre: SymRegFile,
    post: SymRegFile,
    allow_mul: bool,
) -> bool {
    exists|mid: SymRegFile|
        match line {
            FlatPtxLine::Inst { inst } => pure_step_valid(l, env, pre, inst, mid) && (allow_mul
                || !(inst is MulRnF32)),
            _ => false,
        } && sym_subsumes(mid, post)
}

pub proof fn lemma_sym_subsumes_trans(a: SymRegFile, b: SymRegFile, c: SymRegFile)
    requires
        sym_subsumes(a, b),
        sym_subsumes(b, c),
    ensures
        sym_subsumes(a, c),
{
    reveal(sym_subsumes);
}

pub proof fn lemma_pure_line_at_intro(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre: SymRegFile,
    post: SymRegFile,
    allow_mul: bool,
)
    requires
        match line {
            FlatPtxLine::Inst { inst } => pure_step_valid(l, env, pre, inst, post) && (allow_mul
                || !(inst is MulRnF32)),
            _ => false,
        },
    ensures
        pure_line_at(l, env, line, pre, post, allow_mul),
{
    reveal(pure_line_at);
    lemma_sym_subsumes_refl(post);
}

pub proof fn lemma_pure_line_at_weaken(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre: SymRegFile,
    mid: SymRegFile,
    post: SymRegFile,
    allow_mul: bool,
)
    requires
        pure_line_at(l, env, line, pre, mid, allow_mul),
        sym_subsumes(mid, post),
    ensures
        pure_line_at(l, env, line, pre, post, allow_mul),
{
    reveal(pure_line_at);
    let m0 = choose|m0: SymRegFile|
        match line {
            FlatPtxLine::Inst { inst } => pure_step_valid(l, env, pre, inst, m0) && (allow_mul
                || !(inst is MulRnF32)),
            _ => false,
        } && sym_subsumes(m0, mid);
    lemma_sym_subsumes_trans(m0, mid, post);
}

pub proof fn lemma_pure_line_at_elim(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre: SymRegFile,
    post: SymRegFile,
    allow_mul: bool,
) -> (mid: SymRegFile)
    requires
        pure_line_at(l, env, line, pre, post, allow_mul),
    ensures
        match line {
            FlatPtxLine::Inst { inst } => pure_step_valid(l, env, pre, inst, mid) && (allow_mul
                || !(inst is MulRnF32)),
            _ => false,
        },
        sym_subsumes(mid, post),
{
    reveal(pure_line_at);
    choose|mid: SymRegFile|
        match line {
            FlatPtxLine::Inst { inst } => pure_step_valid(l, env, pre, inst, mid) && (allow_mul
                || !(inst is MulRnF32)),
            _ => false,
        } && sym_subsumes(mid, post)
}

#[verifier::opaque]
pub open spec fn acc_regs_distinct(regs: Seq<RegF32>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < regs.len() ==> (#[trigger] regs[i]).id != (#[trigger] regs[j]).id
}

#[verifier::opaque]
pub open spec fn init_sites_sorted(sites: Seq<InitBarSite>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < sites.len() ==> (#[trigger] sites[i]).pc < (#[trigger] sites[j]).pc && (
            sites[i].slot != sites[j].slot || sites[i].is_full != sites[j].is_full
        )
}

pub proof fn lemma_init_sites_sorted_empty()
    ensures
        init_sites_sorted(Seq::empty()),
{
    reveal(init_sites_sorted);
}

pub proof fn lemma_init_sites_sorted_push(old: Seq<InitBarSite>, item: InitBarSite)
    requires
        init_sites_sorted(old),
        forall|i: int|
            0 <= i < old.len() ==> (#[trigger] old[i]).pc < item.pc && (old[i].slot != item.slot
                || old[i].is_full != item.is_full),
    ensures
        init_sites_sorted(old.push(item)),
{
    reveal(init_sites_sorted);
}

pub proof fn lemma_init_sites_sorted_elim(sites: Seq<InitBarSite>)
    requires
        init_sites_sorted(sites),
    ensures
        forall|i: int, j: int|
            0 <= i < j < sites.len() ==> (#[trigger] sites[i]).pc < (#[trigger] sites[j]).pc && (
                sites[i].slot != sites[j].slot || sites[i].is_full != sites[j].is_full
            ),
{
    reveal(init_sites_sorted);
}

#[verifier::opaque]
pub open spec fn store_sites_sorted(sites: Seq<OutStoreSite>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < sites.len() ==> (#[trigger] sites[i]).pc < (#[trigger] sites[j]).pc
}

pub proof fn lemma_store_sites_sorted_empty()
    ensures
        store_sites_sorted(Seq::empty()),
{
    reveal(store_sites_sorted);
}

pub proof fn lemma_store_sites_sorted_push(old: Seq<OutStoreSite>, item: OutStoreSite)
    requires
        store_sites_sorted(old),
        forall|i: int| 0 <= i < old.len() ==> (#[trigger] old[i]).pc < item.pc,
    ensures
        store_sites_sorted(old.push(item)),
{
    reveal(store_sites_sorted);
}

pub proof fn lemma_store_sites_sorted_elim(sites: Seq<OutStoreSite>)
    requires
        store_sites_sorted(sites),
    ensures
        forall|i: int, j: int|
            0 <= i < j < sites.len() ==> (#[trigger] sites[i]).pc < (#[trigger] sites[j]).pc,
{
    reveal(store_sites_sorted);
}

#[verifier::opaque]
pub open spec fn wgmma_pcs_sorted(pcs: Seq<usize>) -> bool {
    forall|i: int, j: int| 0 <= i < j < pcs.len() ==> (#[trigger] pcs[i]) < (#[trigger] pcs[j])
}

pub proof fn lemma_wgmma_pcs_sorted_empty()
    ensures
        wgmma_pcs_sorted(Seq::empty()),
{
    reveal(wgmma_pcs_sorted);
}

pub proof fn lemma_wgmma_pcs_sorted_push(old: Seq<usize>, pc: usize)
    requires
        wgmma_pcs_sorted(old),
        forall|i: int| 0 <= i < old.len() ==> (#[trigger] old[i]) < pc,
    ensures
        wgmma_pcs_sorted(old.push(pc)),
{
    reveal(wgmma_pcs_sorted);
}

#[verifier::opaque]
pub open spec fn mma_loads_sorted(loads: Seq<MmaLoadSite>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < loads.len() ==> (#[trigger] loads[i]).pc < (#[trigger] loads[j]).pc
}

#[verifier::opaque]
pub open spec fn mma_steps_sorted(steps: Seq<MmaStepSite>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < steps.len() ==> (#[trigger] steps[i]).pc < (#[trigger] steps[j]).pc
}

#[verifier::opaque]
pub open spec fn mma_loads_steps_disjoint(
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
) -> bool {
    forall|i: int, j: int|
        0 <= i < loads.len() && 0 <= j < steps.len() ==> (#[trigger] loads[i]).pc != (
        #[trigger] steps[j]).pc
}

#[verifier::opaque]
pub open spec fn mma_steps_ks_ordered(steps: Seq<MmaStepSite>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < steps.len() && (#[trigger] steps[i]).mp == (#[trigger] steps[j]).mp
            && steps[i].np == steps[j].np ==> steps[i].ks < steps[j].ks
}

pub proof fn lemma_mma_empty_sorted()
    ensures
        mma_loads_sorted(Seq::empty()),
        mma_steps_sorted(Seq::empty()),
        mma_loads_steps_disjoint(Seq::empty(), Seq::empty()),
        mma_steps_ks_ordered(Seq::empty()),
{
    reveal(mma_loads_sorted);
    reveal(mma_steps_sorted);
    reveal(mma_loads_steps_disjoint);
    reveal(mma_steps_ks_ordered);
}

pub proof fn lemma_mma_push_load_sorted(
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
    ld: MmaLoadSite,
)
    requires
        mma_loads_sorted(loads),
        mma_loads_steps_disjoint(loads, steps),
        forall|i: int| 0 <= i < loads.len() ==> (#[trigger] loads[i]).pc < ld.pc,
        forall|j: int| 0 <= j < steps.len() ==> (#[trigger] steps[j]).pc < ld.pc,
    ensures
        mma_loads_sorted(loads.push(ld)),
        mma_loads_steps_disjoint(loads.push(ld), steps),
{
    reveal(mma_loads_sorted);
    reveal(mma_loads_steps_disjoint);
}

pub proof fn lemma_mma_push_step_sorted(
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
    st: MmaStepSite,
)
    requires
        mma_steps_sorted(steps),
        mma_loads_steps_disjoint(loads, steps),
        mma_steps_ks_ordered(steps),
        forall|i: int| 0 <= i < loads.len() ==> (#[trigger] loads[i]).pc < st.pc,
        forall|j: int| 0 <= j < steps.len() ==> (#[trigger] steps[j]).pc < st.pc,
        forall|j: int|
            0 <= j < steps.len() && (#[trigger] steps[j]).mp == st.mp && steps[j].np == st.np
                ==> steps[j].ks < st.ks,
    ensures
        mma_steps_sorted(steps.push(st)),
        mma_loads_steps_disjoint(loads, steps.push(st)),
        mma_steps_ks_ordered(steps.push(st)),
{
    reveal(mma_steps_sorted);
    reveal(mma_loads_steps_disjoint);
    reveal(mma_steps_ks_ordered);
}

/// Opaque structural + symbolic validity of an `MmaSync` compute region `[start .. arrive_empty_pc)`.
#[verifier::opaque]
pub open spec fn mma_compute_sites_ok(
    rl: RingLayout,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    acc_regs: Seq<RegF32>,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    start: usize,
    arrive_empty_pc: usize,
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
) -> bool {
    let row_kind_b = if n_panels == 1 {
        LocalMatRow::Lane8
    } else {
        LocalMatRow::Lane16
    };
    let b_panels: nat = if n_panels == 1 { 1nat } else { (n_panels / 2) as nat };
    &&& loads.len() > 0 && steps.len() == (m_panels as nat) * (n_panels as nat) * (k_steps as nat)
    &&& mma_loads_sorted(loads)
    &&& mma_loads_steps_disjoint(loads, steps)
    &&& mma_steps_sorted(steps)
    &&& mma_steps_ks_ordered(steps)
    &&& (forall|i: int|
        0 <= i < loads.len() ==> {
            let ld = #[trigger] loads[i];
            let sym = sym_at[ld.pc as int];
            let next_sym = sym_at[(ld.pc + 1) as int];
            let off_base = if ld.is_a { rl.a_off } else { rl.b_off };
            let sw = if ld.is_a { rl.swizzle_a } else { rl.swizzle_b };
            let rk = if ld.is_a { LocalMatRow::Lane16 } else { row_kind_b };
            &&& start <= ld.pc < arrive_empty_pc
            &&& (if ld.is_a {
                (ld.panel as nat) < m_panels as nat
            } else {
                (ld.panel as nat) < b_panels
            })
            &&& (ld.ks as nat) < k_steps as nat
            &&& ld.dst_r4[0].id != ld.dst_r4[1].id && ld.dst_r4[0].id != ld.dst_r4[2].id
                && ld.dst_r4[0].id != ld.dst_r4[3].id && ld.dst_r4[1].id != ld.dst_r4[2].id
                && ld.dst_r4[1].id != ld.dst_r4[3].id && ld.dst_r4[2].id != ld.dst_r4[3].id
            &&& (forall|j: int| 0 <= j < 4 ==> (ld.dst_r4[j].id as int) < sym.r@.len())
            &&& (ld.addr_r.id as int) < sym.r@.len()
            &&& sym.r@[ld.addr_r.id as int] == (SymU32::SmemSwzAddr {
                region: rl.arena_region,
                slot_stride: rl.slot_stride,
                tile_off: (off_base as int + (ld.panel as int) * 32 * (rl.tile_k as int)) as u32,
                row_kind: rk,
                row_bytes: (2 * (rl.tile_k as int)) as u32,
                col_off: (32 * (ld.ks as int)) as u32,
                swizzle: sw,
            })
            &&& lines[ld.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 {
                    dst_r4: ld.dst_r4,
                    addr_r: ld.addr_r,
                    trans: false,
                },
            })
            &&& next_sym.r@.len() == sym.r@.len()
            &&& next_sym.rd@ == sym.rd@ && next_sym.p@ == sym.p@ && next_sym.f@ == sym.f@
            &&& (forall|r: int|
                0 <= r < sym.r@.len() ==> #[trigger] ldmatrix_r_slot_ok(
                    sym,
                    next_sym,
                    ld.dst_r4,
                    r,
                ))
        })
    &&& (forall|i: int|
        0 <= i < steps.len() ==> {
            let st = #[trigger] steps[i];
            let a_ld = loads[st.a_load_idx as int];
            let b_ld = loads[st.b_load_idx as int];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let b_r2 = if st.b_half == 0 {
                [b_ld.dst_r4[0], b_ld.dst_r4[2]]
            } else {
                [b_ld.dst_r4[1], b_ld.dst_r4[3]]
            };
            &&& start <= st.pc < arrive_empty_pc
            &&& (st.mp as nat) < m_panels as nat && (st.np as nat) < n_panels as nat
            &&& (st.ks as nat) < k_steps as nat
            &&& (st.a_load_idx as int) < loads.len() && (st.b_load_idx as int) < loads.len()
            &&& a_ld.is_a && a_ld.panel == st.mp && a_ld.ks == st.ks
            &&& !b_ld.is_a && b_ld.ks == st.ks
            &&& (if n_panels == 1 {
                b_ld.panel == 0 && st.b_half == 0
            } else {
                b_ld.panel == st.np / 2 && st.b_half == st.np % 2
            })
            &&& a_ld.pc < st.pc && b_ld.pc < st.pc
            &&& mma_step_regs_live(lines, a_ld, b_ld, st)
            &&& f_slots_exact_acc(sym_at[st.pc as int], acc_regs)
            &&& sym_subsumes(sym_at[st.pc as int], sym_at[(st.pc + 1) as int])
            &&& match lines[st.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2: mb_r2, c_f4 },
                } => d_f4@ == seq![
                    acc_regs[acc_base],
                    acc_regs[acc_base + 1],
                    acc_regs[acc_base + 2],
                    acc_regs[acc_base + 3],
                ] && c_f4@ == d_f4@ && a_r4@ == a_ld.dst_r4@ && mb_r2@ == b_r2@,
                _ => false,
            }
        })
    &&& (forall|mp: int, np: int, ks: int|
        0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks < k_steps as int
            ==> #[trigger] has_mma_step(steps, mp as u32, np as u32, ks as u32))
}

pub proof fn lemma_mma_compute_sites_frame(
    rl: RingLayout,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    acc_regs: Seq<RegF32>,
    lines: Seq<FlatPtxLine>,
    sa1: Seq<SymRegFile>,
    sa2: Seq<SymRegFile>,
    start: usize,
    arrive_empty_pc: usize,
    loads: Seq<MmaLoadSite>,
    steps: Seq<MmaStepSite>,
)
    requires
        mma_compute_sites_ok(
            rl, m_panels, n_panels, k_steps, acc_regs, lines, sa1, start, arrive_empty_pc, loads,
            steps,
        ),
        forall|k: int| start <= k <= arrive_empty_pc ==> sa2[k] == sa1[k],
    ensures
        mma_compute_sites_ok(
            rl, m_panels, n_panels, k_steps, acc_regs, lines, sa2, start, arrive_empty_pc, loads,
            steps,
        ),
{
    reveal(mma_compute_sites_ok);
    assert forall|i: int| 0 <= i < loads.len() implies {
        let pc = (#[trigger] loads[i]).pc;
        sa2[pc as int] == sa1[pc as int] && sa2[(pc + 1) as int] == sa1[(pc + 1) as int]
    } by {}
    assert forall|i: int| 0 <= i < steps.len() implies {
        let pc = (#[trigger] steps[i]).pc;
        sa2[pc as int] == sa1[pc as int] && sa2[(pc + 1) as int] == sa1[(pc + 1) as int]
    } by {}
}

impl PipelinePlan {
    /// Post-state symbolic register file after a straight-line / `BarSync` step at `pc`.
    pub open spec fn next_sym_after(&self, pc: usize) -> SymRegFile {
        if pc + 1 == self.loop_hdr_pc {
            self.pre_loop_sym
        } else {
            self.sym_at@[(pc + 1) as int]
        }
    }

    /// True iff `pc` is a pure straight-line instruction stepped by `pure_step_valid`.
    pub open spec fn is_pure_pc(&self, pc: usize) -> bool {
        &&& (pc as int) < self.sym_at@.len()
        &&& pc != self.init_br_pc
        &&& pc != self.init_fence_pc
        &&& pc != self.init_join_pc
        &&& pc != self.barsync_pc
        &&& pc != self.loop_hdr_pc
        &&& pc != self.loop_br_pc
        &&& pc != self.prod_br_pc
        &&& pc != self.wait_empty_pc - 1 && pc != self.wait_empty_pc && pc != self.wait_empty_pc + 1
        &&& pc != self.prod_sites[0].pc && pc != self.prod_sites[1].pc
            && pc != self.prod_sites[2].pc
        &&& pc != self.prod_join_pc
        &&& pc != self.wait_full_pc - 1 && pc != self.wait_full_pc && pc != self.wait_full_pc + 1
        &&& !is_compute_pc(&self.compute, pc)
        &&& pc != self.arrive_empty_pc
        &&& pc != self.loop_back_pc
        &&& pc != self.loop_exit_pc
        &&& pc != self.ret_pc
        &&& !(exists|i: int| 0 <= i < self.init_sites@.len() && (#[trigger] self.init_sites@[i]).pc == pc)
        &&& !(exists|i: int|
            0 <= i < self.store_sites@.len() && (#[trigger] self.store_sites@[i]).pc == pc)
    }

    /// True iff `self.env` matches `cs` and `rl`.
    pub open spec fn env_matches(&self) -> bool {
        &&& self.env.num_threads == self.rl.num_threads
        &&& self.env.batch_dim == self.rl.batch_dim
        &&& self.env.m_dim == self.cs.m_dim
        &&& self.env.n_dim == self.cs.n_dim
        &&& self.env.k_dim == self.cs.k_dim
        &&& self.env.m_axis == self.rl.m_axis
        &&& self.env.n_axis == self.rl.n_axis
        &&& self.env.tile_m == self.rl.tile_m
        &&& self.env.tile_n == self.rl.tile_n
        &&& self.env.tile_k == self.rl.tile_k
        &&& self.env.out_buf == self.rl.out_buf
        &&& self.env.out_elem_bytes == (if self.cs.out_dtype is Bf16 { 2u32 } else { 4u32 })
        &&& self.env.ring_stages == self.rl.stages
        &&& self.env.full_region == self.rl.full_region
        &&& self.env.empty_region == self.rl.empty_region
        &&& self.env.arena_region == self.rl.arena_region
        &&& self.env.slot_stride == self.rl.slot_stride
        &&& match (self.cs.epilogue, self.env.scale_bits) {
            (EpilogueOp::Identity, None) => true,
            (EpilogueOp::Scale { factor }, Some(sb)) => factor.m != i128::MIN
                && Storage::F32.finite(sb as int)
                && Storage::F32.decode(sb as int) == real_dy(factor),
            _ => false,
        }
    }

    /// Compute-flavor geometry + `ComputeSites` validity.
    #[verifier::opaque]
    pub open spec fn compute_valid(&self, l: &CoreLaunch, lines: Seq<FlatPtxLine>) -> bool {
        match (self.kind, &self.compute) {
            (
                PipelineKind::WgmmaSs { n_dim, k_steps },
                ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
            ) => {
                &&& l.target_arch.spec_supports_wgmma()
                &&& self.rl.num_threads == 128
                &&& self.rl.tile_m == 64 && self.rl.tile_n == n_dim
                &&& (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64)
                &&& (k_steps == 1 || k_steps == 2 || k_steps == 4)
                &&& self.rl.tile_k == 16 * k_steps
                &&& (self.rl.swizzle_a is Xor32B || self.rl.swizzle_a is Xor64B
                    || self.rl.swizzle_a is Xor128B)
                &&& (self.rl.swizzle_b is Xor32B || self.rl.swizzle_b is Xor64B
                    || self.rl.swizzle_b is Xor128B)
                &&& swizzle_period_bytes(self.rl.swizzle_a) == 2 * (self.rl.tile_k as int)
                &&& swizzle_period_bytes(self.rl.swizzle_b) == 2 * (self.rl.tile_k as int)
                &&& self.wait_full_pc + 1 < *fence_pc && *commit_pc < *wait_pc
                    && *wait_pc < self.arrive_empty_pc
                &&& step_pcs@.len() == k_steps as nat
                &&& *fence_pc < step_pcs@[0]
                &&& step_pcs@[0] <= step_pcs@[(k_steps - 1) as int]
                &&& step_pcs@[(k_steps - 1) as int] < *commit_pc
                &&& wgmma_pcs_sorted(step_pcs@)
                &&& lines[*fence_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
                &&& sym_subsumes(self.sym_at@[*fence_pc as int], self.sym_at@[(*fence_pc + 1) as int])
                &&& lines[*commit_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaCommitGroup,
                })
                &&& sym_subsumes(
                    self.sym_at@[*commit_pc as int],
                    self.sym_at@[(*commit_pc + 1) as int],
                )
                &&& lines[*wait_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
                })
                &&& f_slots_exact_acc(self.sym_at@[step_pcs@[0] as int], self.acc_regs@)
                &&& f_slots_exact_acc(self.sym_at@[*wait_pc as int], self.acc_regs@)
                &&& (forall|q: int|
                    *fence_pc < q < *wait_pc && !is_compute_pc(&self.compute, q as usize)
                        ==> !line_is_mov_f32(#[trigger] lines[q]))
                &&& sym_subsumes(self.sym_at@[*wait_pc as int], self.sym_at@[(*wait_pc + 1) as int])
                &&& (forall|ks: int|
                    0 <= ks < step_pcs@.len() ==> {
                        let pc = #[trigger] step_pcs@[ks];
                        let sym = self.sym_at@[pc as int];
                        &&& sym_subsumes(sym, self.sym_at@[(pc + 1) as int])
                        &&& match lines[pc as int] {
                            FlatPtxLine::Inst {
                                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                                    d_regs,
                                    desc_a,
                                    desc_b,
                                    n_dim: nd,
                                    scale_d,
                                    trans_a,
                                    trans_b,
                                },
                            } => nd == n_dim && scale_d && !trans_a && !trans_b
                                && d_regs@ == self.acc_regs@
                                && (desc_a.id as int) < sym.rd@.len()
                                && (desc_b.id as int) < sym.rd@.len()
                                && sym.rd@[desc_a.id as int] == (SymU64::GmmaDesc {
                                    region: self.rl.arena_region,
                                    slot_stride: self.rl.slot_stride,
                                    tile_off: self.rl.a_off,
                                    sub_off: (32 * ks) as u32,
                                    swizzle: self.rl.swizzle_a,
                                })
                                && sym.rd@[desc_b.id as int] == (SymU64::GmmaDesc {
                                    region: self.rl.arena_region,
                                    slot_stride: self.rl.slot_stride,
                                    tile_off: self.rl.b_off,
                                    sub_off: (32 * ks) as u32,
                                    swizzle: self.rl.swizzle_b,
                                }),
                            _ => false,
                        }
                    })
            },
            (
                PipelineKind::MmaSync { m_panels, n_panels, k_steps },
                ComputeSites::Mma { loads, steps },
            ) => {
                &&& (l.target_arch.spec_is_hopper() || l.target_arch.spec_is_blackwell())
                &&& self.rl.num_threads == 32
                &&& (m_panels == 1 || m_panels == 2)
                &&& (n_panels == 1 || n_panels == 2 || n_panels == 4)
                &&& (k_steps == 1 || k_steps == 2 || k_steps == 4)
                &&& self.rl.tile_m == 16 * m_panels && self.rl.tile_n == 8 * n_panels
                    && self.rl.tile_k == 16 * k_steps
                &&& loads@.len() > 0 && steps@.len() == (m_panels as nat) * (n_panels as nat) * (
                    k_steps as nat
                )
                &&& self.wait_full_pc + 1 < loads@[0].pc < self.arrive_empty_pc
                &&& self.wait_full_pc + 1 < steps@.last().pc < self.arrive_empty_pc
                &&& mma_compute_sites_ok(
                    self.rl,
                    m_panels,
                    n_panels,
                    k_steps,
                    self.acc_regs@,
                    lines,
                    self.sym_at@,
                    (self.wait_full_pc + 2) as usize,
                    self.arrive_empty_pc,
                    loads@,
                    steps@,
                )
            },
            _ => false,
        }
    }

    /// Geometry, contraction-spec, ring-layout, and numerical error-plan validity.
    #[verifier::opaque]
    pub open spec fn geo_valid(&self, s: &OpSpec, l: &CoreLaunch) -> bool {
        let has_scale = matches!(self.cs.epilogue, EpilogueOp::Scale { .. });
        let scale_abs = match self.cs.epilogue {
            EpilogueOp::Identity => CoreDy { m: 1, e: 0 },
            EpilogueOp::Scale { factor } => CoreDy {
                m: if factor.m < 0 { (-factor.m) as i128 } else { factor.m },
                e: factor.e,
            },
        };
        &&& self.cs.valid(s)
        &&& self.rl.valid(s, l, &self.cs)
        &&& self.env_matches()
        &&& grid_matches_ring(s, l, &self.cs, self.rl, self.kind, self.err)
        &&& self.err.sound(
            l.target_arch,
            self.cs.bound_lhs,
            self.cs.bound_rhs,
            self.cs.out_dtype,
            self.cs.k_dim.max_val(),
            self.cs.abs_tol,
            has_scale,
            scale_abs,
        )
    }

    /// Pure straight-line instruction validity for all `is_pure_pc` positions.
    #[verifier::opaque]
    pub open spec fn pure_lines_valid(&self, l: &CoreLaunch, lines: Seq<FlatPtxLine>) -> bool {
        forall|pc: usize|
            #[trigger] self.is_pure_pc(pc) ==> (pc as int) + 1 < lines.len() && pure_line_at(
                l,
                self.env,
                lines[pc as int],
                self.sym_at@[pc as int],
                self.next_sym_after(pc),
                (pc as int) >= (self.loop_exit_pc as int),
            )
    }

    /// Structural skeleton, control-flow, barrier/TMA, and epilogue store-site validity.
    #[verifier::opaque]
    pub open spec fn sites_valid(&self, p: &KernelProgram, l: &CoreLaunch, lines: Seq<FlatPtxLine>) -> bool {
        let num_acc = self.kind.num_acc();
        &&& lines.len() >= 10
        &&& self.sym_at@.len() == lines.len()
        &&& self.ret_pc + 1 == lines.len()
        &&& lines[self.ret_pc as int] is Ret
        &&& (forall|pc: int|
            0 <= pc < self.sym_at@.len() ==> (#[trigger] self.sym_at@[pc]).r@.len() == p.reg_r_count as nat
                && self.sym_at@[pc].rd@.len() == p.reg_rd_count as nat
                && self.sym_at@[pc].p@.len() == p.reg_p_count as nat
                && self.sym_at@[pc].f@.len() == p.reg_f_count as nat)
        &&& (forall|i: int| 0 <= i < p.reg_r_count as int ==> self.sym_at@[0].r@[i] == SymU32::Unknown)
        &&& (forall|i: int| 0 <= i < p.reg_rd_count as int ==> self.sym_at@[0].rd@[i] == SymU64::Unknown)
        &&& (forall|i: int| 0 <= i < p.reg_p_count as int ==> self.sym_at@[0].p@[i] == SymPred::Unknown)
        &&& (forall|i: int| 0 <= i < p.reg_f_count as int ==> self.sym_at@[0].f@[i] == SymF32::Unknown)
        // Accumulator registers
        &&& self.acc_regs@.len() == num_acc
        &&& (forall|i: int| 0 <= i < num_acc ==> (self.acc_regs@[i].id as int) < p.reg_f_count as int)
        &&& acc_regs_distinct(self.acc_regs@)
        &&& self.pre_loop_sym.r@.len() == p.reg_r_count as nat
        &&& self.pre_loop_sym.rd@.len() == p.reg_rd_count as nat
        &&& self.pre_loop_sym.p@.len() == p.reg_p_count as nat
        &&& self.pre_loop_sym.f@.len() == p.reg_f_count as nat
        // Landmark ordering
        &&& 0 < self.init_br_pc < self.init_fence_pc && self.init_fence_pc < self.init_join_pc
        &&& self.init_join_pc < self.barsync_pc && self.barsync_pc < self.loop_hdr_pc
        &&& self.loop_br_pc == self.loop_hdr_pc + 2
        &&& self.loop_br_pc < self.prod_br_pc
        &&& self.prod_br_pc + 1 < self.wait_empty_pc
        &&& self.wait_empty_pc + 1 < self.prod_sites[0].pc
        &&& self.prod_sites[0].pc < self.prod_sites[1].pc
        &&& self.prod_sites[1].pc < self.prod_sites[2].pc
        &&& self.prod_sites[2].pc < self.prod_join_pc
        &&& self.prod_join_pc + 1 < self.wait_full_pc
        &&& self.wait_full_pc + 1 < self.arrive_empty_pc
        &&& self.arrive_empty_pc < self.loop_back_pc
        &&& self.loop_exit_pc == self.loop_back_pc + 1
        &&& self.loop_exit_pc < self.ret_pc
        // Init block: BranchIf(tid == 0) + 2*stages MbarrierInit + Fence + Label(join)
        &&& match (lines[self.init_br_pc as int], lines[self.init_join_pc as int]) {
            (
                FlatPtxLine::BranchIf { pred, negated: true, target_label },
                FlatPtxLine::Label { id },
            ) => target_label == id && spec_find_label(lines, target_label) == Some(
                self.init_join_pc as nat,
            ) && (pred.id as int) < p.reg_p_count as int
                && self.sym_at@[self.init_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero
                && sym_subsumes(
                    self.sym_at@[self.init_br_pc as int],
                    self.sym_at@[(self.init_br_pc + 1) as int],
                ) && sym_subsumes(
                self.sym_at@[self.init_br_pc as int],
                self.sym_at@[self.init_join_pc as int],
            ) && sym_subsumes(
                self.sym_at@[self.init_join_pc as int],
                self.sym_at@[(self.init_join_pc + 1) as int],
            ),
            _ => false,
        }
        &&& self.init_sites@.len() == 2 * (self.rl.stages as nat)
        &&& init_sites_sorted(self.init_sites@)
        &&& (forall|i: int|
            0 <= i < self.init_sites@.len() ==> {
                let st = #[trigger] self.init_sites@[i];
                let expected = if st.is_full { 1u32 } else { self.rl.num_threads };
                let reg = if st.is_full { self.rl.full_region } else { self.rl.empty_region };
                &&& self.init_br_pc < st.pc < self.init_fence_pc
                &&& (st.slot as nat) < self.rl.stages as nat
                &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: st.target,
                        expected_arrivals: expected,
                    },
                })
                &&& mbar_target_matches(
                    self.sym_at@[st.pc as int],
                    st.target,
                    reg,
                    0,
                    ((st.slot as int) * 8) as u32,
                )
                &&& sym_subsumes(self.sym_at@[st.pc as int], self.sym_at@[(st.pc + 1) as int])
            })
        &&& (forall|si: u32, is_full: bool|
            (si as nat) < self.rl.stages as nat ==> #[trigger] has_init_site(
                self.init_sites@,
                si,
                is_full,
            ))
        &&& lines[self.init_fence_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        })
        &&& sym_subsumes(
            self.sym_at@[self.init_fence_pc as int],
            self.sym_at@[(self.init_fence_pc + 1) as int],
        )
        // BarSync
        &&& lines[self.barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
        &&& sym_subsumes(
            self.sym_at@[self.barsync_pc as int],
            self.next_sym_after(self.barsync_pc),
        )
        // Loop header, condition, branch, backedge, exit
        &&& sym_entry_compat(
            self.pre_loop_sym,
            self.sym_at@[self.loop_hdr_pc as int],
        )
        &&& sym_backedge_compat(
            self.sym_at@[self.loop_back_pc as int],
            self.sym_at@[self.loop_hdr_pc as int],
        )
        &&& (forall|i: int|
            0 <= i < num_acc ==> self.sym_at@[self.loop_hdr_pc as int].f@[
                (#[trigger] self.acc_regs@[i]).id as int
            ] == SymF32::Acc(i as u32))
        &&& match (
            lines[self.loop_hdr_pc as int],
            lines[self.loop_br_pc as int],
            lines[self.loop_back_pc as int],
            lines[self.loop_exit_pc as int],
        ) {
            (
                FlatPtxLine::Label { id: l_hdr },
                FlatPtxLine::BranchIf { pred, negated: true, target_label: l_ex },
                FlatPtxLine::Branch { target_label: l_bk },
                FlatPtxLine::Label { id: l_ex2 },
            ) => l_bk == l_hdr && l_ex == l_ex2
                && spec_find_label(lines, l_hdr) == Some(self.loop_hdr_pc as nat)
                && spec_find_label(lines, l_ex) == Some(self.loop_exit_pc as nat)
                && (pred.id as int) < p.reg_p_count as int
                && self.sym_at@[self.loop_br_pc as int].p@[pred.id as int] == SymPred::LoopCond
                && sym_subsumes(
                    self.sym_at@[self.loop_hdr_pc as int],
                    self.sym_at@[(self.loop_hdr_pc + 1) as int],
                ) && sym_subsumes(
                self.sym_at@[self.loop_br_pc as int],
                self.sym_at@[(self.loop_br_pc + 1) as int],
            ) && sym_subsumes(
                self.sym_at@[self.loop_br_pc as int],
                self.sym_at@[self.loop_exit_pc as int],
            ) && sym_subsumes(
                self.sym_at@[self.loop_exit_pc as int],
                self.sym_at@[(self.loop_exit_pc + 1) as int],
            ),
            _ => false,
        }
        // Producer branch + wait_empty + 3 producer ops (any order) + join
        &&& match (lines[self.prod_br_pc as int], lines[self.prod_join_pc as int]) {
            (
                FlatPtxLine::BranchIf { pred, negated: true, target_label },
                FlatPtxLine::Label { id },
            ) => target_label == id && spec_find_label(lines, target_label) == Some(
                self.prod_join_pc as nat,
            ) && (pred.id as int) < p.reg_p_count as int
                && self.sym_at@[self.prod_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero
                && sym_subsumes(
                    self.sym_at@[self.prod_br_pc as int],
                    self.sym_at@[(self.prod_br_pc + 1) as int],
                ) && sym_subsumes(
                self.sym_at@[self.prod_br_pc as int],
                self.sym_at@[self.prod_join_pc as int],
            ) && sym_subsumes(
                self.sym_at@[self.prod_join_pc as int],
                self.sym_at@[(self.prod_join_pc + 1) as int],
            ),
            _ => false,
        }
        &&& match (
            lines[(self.wait_empty_pc - 1) as int],
            lines[self.wait_empty_pc as int],
            lines[(self.wait_empty_pc + 1) as int],
        ) {
            (
                FlatPtxLine::Label { id: l_we },
                FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } },
                FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_we2 },
            ) => l_we == l_we2 && pred == pred2
                && spec_find_label(lines, l_we) == Some((self.wait_empty_pc - 1) as nat)
                && (pred.id as int) < p.reg_p_count as int
                && mbar_target_matches(
                    self.sym_at@[self.wait_empty_pc as int],
                    target,
                    self.rl.empty_region,
                    8,
                    0,
                )
                && parity_matches(
                    self.sym_at@[self.wait_empty_pc as int],
                    parity,
                    SymU32::RingParityFlip,
                )
                && sym_subsumes(
                    self.sym_at@[(self.wait_empty_pc - 1) as int],
                    self.sym_at@[self.wait_empty_pc as int],
                )
                && sym_subsumes(
                    self.sym_at@[(self.wait_empty_pc + 1) as int],
                    self.sym_at@[(self.wait_empty_pc - 1) as int],
                )
                && sym_subsumes(
                    self.sym_at@[(self.wait_empty_pc + 1) as int],
                    self.sym_at@[(self.wait_empty_pc + 2) as int],
                )
                && self.sym_at@[(self.wait_empty_pc + 1) as int].r@
                    == self.sym_at@[self.wait_empty_pc as int].r@
                && self.sym_at@[(self.wait_empty_pc + 1) as int].rd@
                    == self.sym_at@[self.wait_empty_pc as int].rd@
                && self.sym_at@[(self.wait_empty_pc + 1) as int].f@
                    == self.sym_at@[self.wait_empty_pc as int].f@
                && (forall|k: int|
                    0 <= k < p.reg_p_count as int ==> #[trigger] wait_pred_slot_ok(
                        self.sym_at@[self.wait_empty_pc as int],
                        self.sym_at@[(self.wait_empty_pc + 1) as int],
                        pred.id,
                        k,
                    )),
            _ => false,
        }
        &&& self.prod_sites[0].op != self.prod_sites[1].op
        &&& self.prod_sites[0].op != self.prod_sites[2].op
        &&& self.prod_sites[1].op != self.prod_sites[2].op
        &&& (forall|i: int|
            0 <= i < 3 ==> {
                let ps = #[trigger] self.prod_sites@[i];
                let sym = self.sym_at@[ps.pc as int];
                &&& sym_subsumes(sym, self.sym_at@[(ps.pc + 1) as int])
                &&& match (ps.op, lines[ps.pc as int]) {
                    (
                        ProducerOp::TmaA,
                        FlatPtxLine::Inst {
                            inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
                        },
                    ) => map_id == self.rl.a_map_id
                        && (desc_rd.id as int) < sym.rd@.len()
                        && sym.rd@[desc_rd.id as int] == (SymU64::TmaDesc {
                            param_id: self.rl.a_param_id,
                            map_id: self.rl.a_map_id,
                        })
                        && (dst_smem.id as int) < sym.r@.len()
                        && sym.r@[dst_smem.id as int] == (SymU32::SmemAddr {
                            region: self.rl.arena_region,
                            slot_stride: self.rl.slot_stride,
                            const_off: self.rl.a_off,
                        })
                        && mbar_target_matches(sym, mbar, self.rl.full_region, 8, 0)
                        && match self.rl.batch_dim {
                            None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len()
                                && (coords@[1].id as int) < sym.r@.len()
                                && sym.r@[coords@[0].id as int] == SymU32::LoopK
                                && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                                    axis: self.rl.m_axis,
                                    tile: self.rl.tile_m,
                                }),
                            Some((ba, _)) => coords@.len() == 3
                                && (coords@[0].id as int) < sym.r@.len()
                                && (coords@[1].id as int) < sym.r@.len()
                                && (coords@[2].id as int) < sym.r@.len()
                                && sym.r@[coords@[0].id as int] == SymU32::LoopK
                                && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                                    axis: self.rl.m_axis,
                                    tile: self.rl.tile_m,
                                }) && sym.r@[coords@[2].id as int] == SymU32::Cta(ba),
                        },
                    (
                        ProducerOp::TmaB,
                        FlatPtxLine::Inst {
                            inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
                        },
                    ) => map_id == self.rl.b_map_id
                        && (desc_rd.id as int) < sym.rd@.len()
                        && sym.rd@[desc_rd.id as int] == (SymU64::TmaDesc {
                            param_id: self.rl.b_param_id,
                            map_id: self.rl.b_map_id,
                        })
                        && (dst_smem.id as int) < sym.r@.len()
                        && sym.r@[dst_smem.id as int] == (SymU32::SmemAddr {
                            region: self.rl.arena_region,
                            slot_stride: self.rl.slot_stride,
                            const_off: self.rl.b_off,
                        })
                        && mbar_target_matches(sym, mbar, self.rl.full_region, 8, 0)
                        && match self.rl.batch_dim {
                            None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len()
                                && (coords@[1].id as int) < sym.r@.len()
                                && sym.r@[coords@[0].id as int] == SymU32::LoopK
                                && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                                    axis: self.rl.n_axis,
                                    tile: self.rl.tile_n,
                                }),
                            Some((ba, _)) => coords@.len() == 3
                                && (coords@[0].id as int) < sym.r@.len()
                                && (coords@[1].id as int) < sym.r@.len()
                                && (coords@[2].id as int) < sym.r@.len()
                                && sym.r@[coords@[0].id as int] == SymU32::LoopK
                                && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                                    axis: self.rl.n_axis,
                                    tile: self.rl.tile_n,
                                }) && sym.r@[coords@[2].id as int] == SymU32::Cta(ba),
                        },
                    (
                        ProducerOp::ExpectTx,
                        FlatPtxLine::Inst {
                            inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
                        },
                    ) => tx_bytes == self.rl.a_bytes + self.rl.b_bytes
                        && mbar_target_matches(sym, target, self.rl.full_region, 8, 0),
                    _ => false,
                }
            })
        // Consumer wait_full
        &&& match (
            lines[(self.wait_full_pc - 1) as int],
            lines[self.wait_full_pc as int],
            lines[(self.wait_full_pc + 1) as int],
        ) {
            (
                FlatPtxLine::Label { id: l_wf },
                FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } },
                FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_wf2 },
            ) => l_wf == l_wf2 && pred == pred2
                && spec_find_label(lines, l_wf) == Some((self.wait_full_pc - 1) as nat)
                && (pred.id as int) < p.reg_p_count as int
                && mbar_target_matches(
                    self.sym_at@[self.wait_full_pc as int],
                    target,
                    self.rl.full_region,
                    8,
                    0,
                )
                && parity_matches(
                    self.sym_at@[self.wait_full_pc as int],
                    parity,
                    SymU32::RingParity,
                )
                && sym_subsumes(
                    self.sym_at@[(self.wait_full_pc - 1) as int],
                    self.sym_at@[self.wait_full_pc as int],
                )
                && sym_subsumes(
                    self.sym_at@[(self.wait_full_pc + 1) as int],
                    self.sym_at@[(self.wait_full_pc - 1) as int],
                )
                && sym_subsumes(
                    self.sym_at@[(self.wait_full_pc + 1) as int],
                    self.sym_at@[(self.wait_full_pc + 2) as int],
                )
                && self.sym_at@[(self.wait_full_pc + 1) as int].r@
                    == self.sym_at@[self.wait_full_pc as int].r@
                && self.sym_at@[(self.wait_full_pc + 1) as int].rd@
                    == self.sym_at@[self.wait_full_pc as int].rd@
                && self.sym_at@[(self.wait_full_pc + 1) as int].f@
                    == self.sym_at@[self.wait_full_pc as int].f@
                && (forall|k: int|
                    0 <= k < p.reg_p_count as int ==> #[trigger] wait_pred_slot_ok(
                        self.sym_at@[self.wait_full_pc as int],
                        self.sym_at@[(self.wait_full_pc + 1) as int],
                        pred.id,
                        k,
                    )),
            _ => false,
        }
        // Compute region
        &&& self.compute_valid(l, lines)
        // Consumer arrive_empty
        &&& match lines[self.arrive_empty_pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } =>
                mbar_target_matches(
                    self.sym_at@[self.arrive_empty_pc as int],
                    target,
                    self.rl.empty_region,
                    8,
                    0,
                ) && sym_subsumes(
                    self.sym_at@[self.arrive_empty_pc as int],
                    self.sym_at@[(self.arrive_empty_pc + 1) as int],
                ),
            _ => false,
        }
        // Epilogue stores covering 0..num_acc bijectively
        &&& self.store_sites@.len() == num_acc
        &&& store_sites_sorted(self.store_sites@)
        &&& (forall|i: int|
            0 <= i < num_acc ==> {
                let st = #[trigger] self.store_sites@[i];
                let sym = self.sym_at@[st.pc as int];
                let (want_r, want_c) = self.kind.acc_offset(st.acc_idx as nat);
                let expected_f = match self.env.scale_bits {
                    None => SymF32::Acc(st.acc_idx),
                    Some(sb) => SymF32::ScaledAcc { idx: st.acc_idx, factor_bits: sb },
                };
                let want_warp_mul: u32 = match self.kind {
                    PipelineKind::WgmmaSs { .. } => 16u32,
                    PipelineKind::MmaSync { .. } => 0u32,
                };
                &&& self.loop_exit_pc < st.pc < self.ret_pc
                &&& (st.acc_idx as nat) < num_acc
                &&& sym_subsumes(sym, self.sym_at@[(st.pc + 1) as int])
                &&& (st.addr_rd.id as int) < sym.rd@.len()
                &&& (st.val_f.id as int) < sym.f@.len()
                &&& sym.f@[st.val_f.id as int] == expected_f
                &&& match self.cs.out_dtype {
                    Storage::F32 => lines[st.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StGlobalF32 { addr_rd: st.addr_rd, val_f: st.val_f },
                    }),
                    Storage::Bf16 => match lines[st.pc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h },
                        } => addr_rd == st.addr_rd && val_f == st.val_f
                            && (tmp_h.id as int) < p.reg_h_count as int,
                        _ => false,
                    },
                    _ => false,
                }
                &&& match sym.rd@[st.addr_rd.id as int] {
                    SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                        let eb = self.env.out_elem_bytes as int;
                        let dr = want_r - (elem.row.extra_row as int);
                        let dc = want_c - (elem.col.extra_col as int);
                        &&& buf_id == self.rl.out_buf && elem_bytes == self.env.out_elem_bytes
                        &&& flat_out_in_bounds_spec(self.env, elem)
                        &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                        &&& elem.col.use_pair
                        &&& dr >= 0 && dc >= 0
                        &&& if dr == 0 {
                            extra_bytes as int == dc * eb
                        } else {
                            match self.cs.n_dim {
                                DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int)
                                    + dc) * eb,
                                _ => false,
                            }
                        }
                    },
                    _ => false,
                }
            })
        &&& (forall|a: u32|
            (a as nat) < num_acc ==> #[trigger] has_store_site(self.store_sites@, a))
    }

    /// Full structural, symbolic, ring, and numerical soundness of `PipelinePlan`.
    pub open spec fn valid(&self, s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, lines: Seq<FlatPtxLine>) -> bool {
        &&& self.geo_valid(s, l)
        &&& self.compute_valid(l, lines)
        &&& self.pure_lines_valid(l, lines)
        &&& self.sites_valid(p, l, lines)
    }
}

/// True iff `line` writes `%r` register `id` (used to verify MMA `ldmatrix` register liveness).
pub open spec fn line_writes_r(line: FlatPtxLine, id: u32) -> bool {
    match line {
        FlatPtxLine::Inst { inst } => match inst_dst_r(inst) {
            Some(d) => d == id,
            None => match inst {
                KernelInst::SmemBase { dst_r, .. } | KernelInst::CvtRnBf16x2F32 { dst_r, .. } => {
                    dst_r.id == id
                },
                KernelInst::LdMatrixX4B16 { dst_r4, .. } => dst_r4[0].id == id || dst_r4[1].id == id
                    || dst_r4[2].id == id || dst_r4[3].id == id,
                _ => false,
            },
        },
        _ => false,
    }
}

// ============================================================================
// Proof Helpers Shared by `cta_wgmma` and `cta_mma`
// ============================================================================
pub proof fn lemma_sym_subsumes_agrees(
    strong: SymRegFile,
    weak: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        sym_subsumes(strong, weak),
        strong.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        weak.agrees(s, l, inp, place, ctx, ec, th, iv),
{
    reveal(sym_subsumes);
    reveal(SymRegFile::agrees);
}

pub proof fn lemma_sym_entry_agrees(
    pre: SymRegFile,
    hdr: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        sym_entry_compat(pre, hdr),
        ec.stages >= 2 && ec.iter == 0,
        forall|k: int|
            0 <= k < ec.acc_words.len() ==> ec.acc_words[k] == 0 && ec.acc_ideals[k] == Cut::point(
                0real,
            ),
        forall|k: int| 0 <= k < ec.acc_has_override.len() ==> !ec.acc_has_override[k],
        ec.acc_words.len() == ec.acc_ideals.len(),
        pre.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        hdr.agrees(s, l, inp, place, ctx, ec, th, iv),
{
    reveal(sym_entry_compat);
    reveal(SymRegFile::agrees);
    lemma_small_mod(0, ec.stages);
    lemma_basic_div(0, ec.stages as int);
    assert(0nat % ec.stages == 0 && 0nat / ec.stages == 0);
}

proof fn lemma_eval_sym_u32_backedge(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    b_v: SymU32,
    h_v: SymU32,
)
    requires
        ec.stages >= 2,
        match h_v {
            SymU32::Unknown => true,
            SymU32::LoopK => b_v is LoopKNext,
            SymU32::RingSlot => b_v is RingSlotAdv,
            SymU32::RingParity => b_v is RingParityAdv,
            SymU32::RingParityFlip => b_v is RingEmptyParityAdv,
            v => b_v == v && sym_u32_iter_indep(v),
        },
    ensures
        h_v is Unknown || eval_sym_u32(
            s,
            l,
            inp,
            place,
            ctx,
            SymEvalCtx { iter: ec.iter + 1, ..ec },
            h_v,
        ) == eval_sym_u32(s, l, inp, place, ctx, ec, b_v),
{
    match h_v {
        SymU32::Unknown
        | SymU32::LoopK
        | SymU32::RingSlot
        | SymU32::RingParity
        | SymU32::RingParityFlip
        | SymU32::SmemAddr { .. }
        | SymU32::SmemSwzAddr { .. }
        | SymU32::GmmaShr4 { .. }
        | SymU32::GmmaLo14 { .. } => {},
        _ => {},
    }
}

proof fn lemma_eval_sym_u64_backedge(
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    v: SymU64,
)
    requires
        ec.stages >= 2,
        sym_u64_iter_indep(v),
    ensures
        eval_sym_u64(l, inp, place, ctx, SymEvalCtx { iter: ec.iter + 1, ..ec }, v) == eval_sym_u64(
            l,
            inp,
            place,
            ctx,
            ec,
            v,
        ),
{
    match v {
        SymU64::GmmaWideLo14 { .. } | SymU64::GmmaDesc { .. } => {},
        _ => {},
    }
}

pub proof fn lemma_sym_backedge_agrees(
    back: SymRegFile,
    hdr: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        sym_backedge_compat(back, hdr),
        ec.stages >= 2,
        back.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        hdr.agrees(s, l, inp, place, ctx, SymEvalCtx { iter: ec.iter + 1, ..ec }, th, iv),
{
    reveal(sym_backedge_compat);
    reveal(SymRegFile::agrees);
    let ec2 = SymEvalCtx { iter: ec.iter + 1, ..ec };
    assert forall|i: int| 0 <= i < hdr.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec2,
        #[trigger] hdr.r@[i],
    ) {
        Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
        None => true,
    } by {
        lemma_eval_sym_u32_backedge(s, l, inp, place, ctx, ec, back.r@[i], hdr.r@[i]);
        assert(match eval_sym_u32(s, l, inp, place, ctx, ec, back.r@[i]) {
            Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
            None => true,
        });
    }
    assert forall|i: int| 0 <= i < hdr.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec2,
        #[trigger] hdr.rd@[i],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
        None => true,
    } by {
        if !(hdr.rd@[i] is Unknown) {
            lemma_eval_sym_u64_backedge(l, inp, place, ctx, ec, hdr.rd@[i]);
            assert(match eval_sym_u64(l, inp, place, ctx, ec, back.rd@[i]) {
                Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
                None => true,
            });
        }
    }
    assert forall|i: int| 0 <= i < hdr.p@.len() implies match eval_sym_pred(
        ctx,
        ec2,
        #[trigger] hdr.p@[i],
    ) {
        Some(b) => th.p[i] == Some(b),
        None => true,
    } by {
        assert(match eval_sym_pred(ctx, ec, back.p@[i]) {
            Some(b) => th.p[i] == Some(b),
            None => true,
        });
    }
    assert forall|i: int| 0 <= i < hdr.f@.len() implies match eval_sym_f32(
        ec2,
        #[trigger] hdr.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i] == Some(
            bits,
        ) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (sym_f32_needs_override(
            ec2, hdr.f@[i],
        ) ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        assert(match eval_sym_f32(ec, back.f@[i]) {
            Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i]
                == Some(bits) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (
                sym_f32_needs_override(ec, back.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)
            ),
            None => true,
        });
    }
}

proof fn lemma_pure_line_no_collective(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre: SymRegFile,
    post: SymRegFile,
    allow_mul: bool,
    scope: CollectiveScope,
)
    requires
        pure_line_at(l, env, line, pre, post, allow_mul),
    ensures
        line is Inst,
        !line_in_scope(line, scope),
{
    reveal(pure_line_at);
}

proof fn lemma_plan_branch_is_known(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    bpc: int,
)
    requires
        plan.valid(s, p, l, lines),
        0 <= bpc < lines.len(),
        lines[bpc] is BranchIf,
    ensures
        bpc == plan.init_br_pc || bpc == plan.prod_br_pc || bpc == plan.wait_empty_pc + 1
            || bpc == plan.wait_full_pc + 1 || bpc == plan.loop_br_pc,
{
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(PipelinePlan::pure_lines_valid);
    if !(bpc == plan.init_br_pc || bpc == plan.prod_br_pc || bpc == plan.wait_empty_pc + 1
        || bpc == plan.wait_full_pc + 1 || bpc == plan.loop_br_pc) {
        assert(plan.is_pure_pc(bpc as usize)) by {
            if exists|i: int| 0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc == bpc {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc == bpc;
                assert(lines[bpc] is Inst);
            }
            if exists|i: int| 0 <= i < plan.store_sites@.len() && plan.store_sites@[i].pc == bpc {
                let i = choose|i: int|
                    0 <= i < plan.store_sites@.len() && plan.store_sites@[i].pc == bpc;
                assert(lines[bpc] is Inst);
            }
            if is_compute_pc(&plan.compute, bpc as usize) {
                assert(lines[bpc] is Inst);
            }
        }
        lemma_pure_line_no_collective(
            l,
            plan.env,
            lines[bpc],
            plan.sym_at@[bpc],
            plan.next_sym_after(bpc as usize),
            bpc >= plan.loop_exit_pc as int,
            CollectiveScope::Block,
        );
    }
}

proof fn lemma_plan_loop_branch_controls(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        plan.valid(s, p, l, lines),
    ensures
        !branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Block),
        match plan.kind {
            PipelineKind::WgmmaSs { .. } => {
                &&& !branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Warp)
                &&& branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Warpgroup)
            },
            PipelineKind::MmaSync { .. } => {
                &&& branch_controls_scope(lines, plan.loop_br_pc as int, CollectiveScope::Warp)
                &&& !branch_controls_scope(
                    lines,
                    plan.loop_br_pc as int,
                    CollectiveScope::Warpgroup,
                )
            },
        },
{
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(PipelinePlan::pure_lines_valid);
    let bpc = plan.loop_br_pc as int;
    assert(guards::join(lines, bpc) == plan.loop_exit_pc as int);
    match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { .. }, ComputeSites::Wgmma { fence_pc, .. }) => {
            assert(bpc < *fence_pc < plan.loop_exit_pc
                && line_in_scope(lines[*fence_pc as int], CollectiveScope::Warpgroup));
            assert forall|i: int| bpc < i < plan.loop_exit_pc as int implies !line_in_scope(
                #[trigger] lines[i],
                CollectiveScope::Block,
            ) && !line_in_scope(lines[i], CollectiveScope::Warp) by {
                let iu = i as usize;
                if plan.is_pure_pc(iu) {
                    lemma_pure_line_no_collective(
                        l, plan.env, lines[i], plan.sym_at@[i], plan.next_sym_after(iu), false,
                        CollectiveScope::Block,
                    );
                    lemma_pure_line_no_collective(
                        l, plan.env, lines[i], plan.sym_at@[i], plan.next_sym_after(iu), false,
                        CollectiveScope::Warp,
                    );
                }
            }
        },
        (PipelineKind::MmaSync { .. }, ComputeSites::Mma { loads, .. }) => {
            let l0 = loads@[0].pc;
            assert(bpc < l0 < plan.loop_exit_pc
                && line_in_scope(lines[l0 as int], CollectiveScope::Warp));
            assert forall|i: int| bpc < i < plan.loop_exit_pc as int implies !line_in_scope(
                #[trigger] lines[i],
                CollectiveScope::Block,
            ) && !line_in_scope(lines[i], CollectiveScope::Warpgroup) by {
                let iu = i as usize;
                if plan.is_pure_pc(iu) {
                    lemma_pure_line_no_collective(
                        l, plan.env, lines[i], plan.sym_at@[i], plan.next_sym_after(iu), false,
                        CollectiveScope::Block,
                    );
                    lemma_pure_line_no_collective(
                        l, plan.env, lines[i], plan.sym_at@[i], plan.next_sym_after(iu), false,
                        CollectiveScope::Warpgroup,
                    );
                }
            }
        },
        _ => {},
    }
}

/// Extract compact `RingLayout` <-> `PipelineKind` tile dimensions from `compute_valid`
/// without exposing `ComputeSites` quantifiers to callers.
pub proof fn lemma_plan_rl_kind_valid(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        plan.valid(s, p, l, lines),
    ensures
        match plan.kind {
            PipelineKind::WgmmaSs { n_dim, k_steps } => plan.rl.num_threads == 128
                && plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16
                || n_dim == 32 || n_dim == 64) && (k_steps == 1 || k_steps == 2 || k_steps == 4)
                && plan.rl.tile_k == 16 * k_steps,
            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => plan.rl.num_threads == 32 && (
                m_panels == 1 || m_panels == 2
            ) && (n_panels == 1 || n_panels == 2 || n_panels == 4) && (k_steps == 1 || k_steps == 2
                || k_steps == 4) && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8
                * n_panels && plan.rl.tile_k == 16 * k_steps,
        },
{
    reveal(PipelinePlan::compute_valid);
}

/// `SymRegFile::agrees` is invariant under changing `th.pc`.
pub proof fn lemma_sym_agrees_with_pc(
    sym: SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    new_pc: nat,
    iv: IdealValues,
)
    requires
        sym.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        sym.agrees(s, l, inp, place, ctx, ec, spec_with_pc(th, new_pc), iv),
{
    reveal(SymRegFile::agrees);
}

proof fn lemma_compute_pc_gt_wf(
    plan: &PipelinePlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    pc: usize,
)
    requires
        plan.compute_valid(l, lines),
        is_compute_pc(&plan.compute, pc),
    ensures
        pc > plan.wait_full_pc + 1,
{
    reveal(PipelinePlan::compute_valid);
    match &plan.compute {
        ComputeSites::Wgmma { step_pcs, .. } => {
            reveal(wgmma_pcs_sorted);
            if exists|k: int| 0 <= k < step_pcs@.len() && step_pcs@[k] == pc {
                let k = choose|k: int| 0 <= k < step_pcs@.len() && step_pcs@[k] == pc;
                assert(step_pcs@[k] >= step_pcs@[0]);
            }
        },
        ComputeSites::Mma { loads, steps } => {
            reveal(mma_compute_sites_ok);
            if exists|k: int| 0 <= k < loads@.len() && loads@[k].pc == pc {
                let k = choose|k: int| 0 <= k < loads@.len() && loads@[k].pc == pc;
                assert(loads@[k].pc > plan.wait_full_pc + 1);
            }
            if exists|k: int| 0 <= k < steps@.len() && steps@[k].pc == pc {
                let k = choose|k: int| 0 <= k < steps@.len() && steps@[k].pc == pc;
                assert(steps@[k].pc > plan.wait_full_pc + 1);
            }
        },
    }
}

/// Exact `branch_controls_scope` characterization for every `BranchIf` in a valid `PipelinePlan`.
pub proof fn lemma_plan_branch_controls(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    bpc: int,
    scope: CollectiveScope,
)
    requires
        plan.valid(s, p, l, lines),
        0 <= bpc < lines.len(),
        lines[bpc] is BranchIf,
    ensures
        bpc == plan.init_br_pc || bpc == plan.prod_br_pc || bpc == plan.wait_empty_pc + 1
            || bpc == plan.wait_full_pc + 1 || bpc == plan.loop_br_pc,
        scope is Block ==> !branch_controls_scope(lines, bpc, scope),
        bpc != plan.loop_br_pc ==> !branch_controls_scope(lines, bpc, scope),
        bpc == plan.loop_br_pc ==> (match plan.kind {
            PipelineKind::WgmmaSs { .. } => {
                &&& !branch_controls_scope(lines, bpc, CollectiveScope::Warp)
                &&& branch_controls_scope(lines, bpc, CollectiveScope::Warpgroup)
            },
            PipelineKind::MmaSync { .. } => {
                &&& branch_controls_scope(lines, bpc, CollectiveScope::Warp)
                &&& !branch_controls_scope(lines, bpc, CollectiveScope::Warpgroup)
            },
        }),
{
    lemma_plan_branch_is_known(plan, s, p, l, lines, bpc);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::pure_lines_valid);
    if bpc == plan.wait_empty_pc + 1 || bpc == plan.wait_full_pc + 1 {
        assert(guards::join(lines, bpc) == bpc);
    } else if bpc == plan.init_br_pc {
        assert(guards::join(lines, bpc) == plan.init_join_pc as int) by {
            let prev_pc = (plan.init_join_pc - 1) as usize;
            assert(!(lines[prev_pc as int] is Branch)) by {
                if prev_pc != plan.init_fence_pc {
                    assert(plan.is_pure_pc(prev_pc)) by {
                        if exists|k: int| 0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc {
                            let k = choose|k: int| 0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc;
                            assert(plan.init_sites@[k].pc < plan.init_fence_pc);
                        }
                        if exists|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc {
                            let k = choose|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc;
                            assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                        }
                        if is_compute_pc(&plan.compute, prev_pc) {
                            lemma_compute_pc_gt_wf(plan, l, lines, prev_pc);
                        }
                    }
                    lemma_pure_line_no_collective(
                        l, plan.env, lines[prev_pc as int], plan.sym_at@[prev_pc as int],
                        plan.next_sym_after(prev_pc), false, scope,
                    );
                }
            }
        }
        assert forall|i: int| bpc < i < plan.init_join_pc as int implies !line_in_scope(
            #[trigger] lines[i],
            scope,
        ) by {
            if i != plan.init_fence_pc && !(exists|k: int|
                0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == i) {
                let iu = i as usize;
                assert(plan.is_pure_pc(iu)) by {
                    if exists|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu {
                        let k = choose|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu;
                        assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                    }
                    if is_compute_pc(&plan.compute, iu) {
                        lemma_compute_pc_gt_wf(plan, l, lines, iu);
                    }
                }
                lemma_pure_line_no_collective(
                    l, plan.env, lines[i], plan.sym_at@[i], plan.next_sym_after(iu), false,
                    scope,
                );
            }
        }
    } else if bpc == plan.prod_br_pc {
        assert(guards::join(lines, bpc) == plan.prod_join_pc as int) by {
            let prev_pc = (plan.prod_join_pc - 1) as usize;
            if prev_pc != plan.prod_sites[2].pc {
                assert(plan.is_pure_pc(prev_pc)) by {
                    if exists|k: int| 0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc {
                        let k = choose|k: int| 0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == prev_pc;
                        assert(plan.init_sites@[k].pc < plan.init_fence_pc);
                    }
                    if exists|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc {
                        let k = choose|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == prev_pc;
                        assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                    }
                    if is_compute_pc(&plan.compute, prev_pc) {
                        lemma_compute_pc_gt_wf(plan, l, lines, prev_pc);
                    }
                }
                lemma_pure_line_no_collective(
                    l, plan.env, lines[prev_pc as int], plan.sym_at@[prev_pc as int],
                    plan.next_sym_after(prev_pc), false, scope,
                );
            }
        }
        assert forall|i: int| bpc < i < plan.prod_join_pc as int implies !line_in_scope(
            #[trigger] lines[i],
            scope,
        ) by {
            let iu = i as usize;
            if iu != plan.wait_empty_pc - 1 && iu != plan.wait_empty_pc && iu != plan.wait_empty_pc
                + 1 && iu != plan.prod_sites[0].pc && iu != plan.prod_sites[1].pc
                && iu != plan.prod_sites[2].pc {
                assert(plan.is_pure_pc(iu)) by {
                    if exists|k: int| 0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == iu {
                        let k = choose|k: int| 0 <= k < plan.init_sites@.len() && plan.init_sites@[k].pc == iu;
                        assert(plan.init_sites@[k].pc < plan.init_fence_pc);
                    }
                    if exists|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu {
                        let k = choose|k: int| 0 <= k < plan.store_sites@.len() && plan.store_sites@[k].pc == iu;
                        assert(plan.store_sites@[k].pc > plan.loop_exit_pc);
                    }
                    if is_compute_pc(&plan.compute, iu) {
                        lemma_compute_pc_gt_wf(plan, l, lines, iu);
                    }
                }
                lemma_pure_line_no_collective(
                    l, plan.env, lines[i], plan.sym_at@[i], plan.next_sym_after(iu), false, scope,
                );
            }
        }
    } else {
        lemma_plan_loop_branch_controls(plan, s, p, l, lines);
    }
}

} // verus!
