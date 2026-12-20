//! Symbolic stepper well-formedness preservation, opaque step wrapper,
//! loop-header construction, backedge checking, and pure-range stepping.
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_exec::*;
use super::super::sym_step::*;
use super::super::WgLayout;
use super::helpers::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// Opaque wrapper around `wg_step_sym_inst` so scanner `while` loops never unfold
/// the 30-arm symbolic transfer relation inside loop invariants.
#[verifier::opaque]
pub(super) open spec fn sym_step_rel(
    ctx: ScanCtx,
    pre: WgSymFile,
    inst: KernelInst,
    post: WgSymFile,
) -> bool {
    wg_step_sym_inst(ctx.lay, ctx.epi_off, ctx.c_pid, pre, inst, post)
}

/// Opaque closed pure-instruction range over a concrete `Seq<ExecWgSymFile>` snapshot.
#[verifier::opaque]
pub(super) open spec fn sym_range_closed(
    ctx: ScanCtx,
    lines: Seq<FlatPtxLine>,
    syms: Seq<ExecWgSymFile>,
    lo: int,
    hi: int,
) -> bool {
    forall|pc: int|
        lo <= pc < hi ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                ctx.lay,
                ctx.epi_off,
                ctx.c_pid,
                syms[pc]@,
                inst,
                syms[pc + 1]@,
            ),
            _ => false,
        }
}

/// Close a freshly-stepped `[lo, hi)` pure range into opaque `sym_range_closed`.
pub(super) proof fn lemma_close_range(
    ctx: ScanCtx,
    lines: Seq<FlatPtxLine>,
    syms: Seq<ExecWgSymFile>,
    range: (int, int),
)
    requires
        0 <= range.0 <= range.1 < syms.len(),
        range.1 <= lines.len(),
        forall|pc: int|
            range.0 <= pc < range.1 ==> match #[trigger] lines[pc] {
                FlatPtxLine::Inst { inst } => sym_step_rel(ctx, syms[pc]@, inst, syms[pc + 1]@),
                _ => false,
            },
    ensures
        sym_range_closed(ctx, lines, syms, range.0, range.1),
{
    reveal(sym_step_rel);
    reveal(sym_range_closed);
}

/// Lift an opaque `sym_range_closed` on an earlier snapshot `s1` to `wg_pure_range_ok` on `sym_vec_view(s2)`.
pub(super) proof fn lemma_closed_to_wg_pure(
    ctx: ScanCtx,
    lines: Seq<FlatPtxLine>,
    s1: Seq<ExecWgSymFile>,
    s2: Seq<ExecWgSymFile>,
    range: (int, int),
)
    requires
        0 <= range.0 <= range.1 < s1.len() <= s2.len(),
        range.1 <= lines.len(),
        sym_range_closed(ctx, lines, s1, range.0, range.1),
        forall|k: int| 0 <= k <= range.1 ==> #[trigger] s2[k] == s1[k],
    ensures
        wg_pure_range_ok(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            lines,
            sym_vec_view(s2),
            range.0,
            range.1,
        ),
{
    reveal(sym_range_closed);
    assert forall|pc: int| range.0 <= pc < range.1 implies match #[trigger] lines[pc] {
        FlatPtxLine::Inst { inst } => wg_step_sym_inst(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            sym_vec_view(s2)[pc],
            inst,
            sym_vec_view(s2)[pc + 1],
        ),
        _ => false,
    } by {
        assert(s2[pc] == s1[pc] && s2[pc + 1] == s1[pc + 1]);
    };
}

/// Lift `wg_pure_range_ok` from one `Seq<WgSymFile>` prefix to a longer `Seq<WgSymFile>`.
pub(super) proof fn lemma_pure_range_congr(
    ctx: ScanCtx,
    lines: Seq<FlatPtxLine>,
    s1: Seq<WgSymFile>,
    s2: Seq<WgSymFile>,
    range: (int, int),
)
    requires
        0 <= range.0 <= range.1 < s1.len() && range.1 < s2.len(),
        wg_pure_range_ok(ctx.lay, ctx.epi_off, ctx.c_pid, lines, s1, range.0, range.1),
        forall|k: int| range.0 <= k <= range.1 ==> #[trigger] s2[k] == s1[k],
    ensures
        wg_pure_range_ok(ctx.lay, ctx.epi_off, ctx.c_pid, lines, s2, range.0, range.1),
{
    assert forall|pc: int| range.0 <= pc < range.1 implies match #[trigger] lines[pc] {
        FlatPtxLine::Inst { inst } => wg_step_sym_inst(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            s2[pc],
            inst,
            s2[pc + 1],
        ),
        _ => false,
    } by {
        assert(s2[pc] == s1[pc] && s2[pc + 1] == s1[pc + 1]);
    };
}

/// Update `pred` to `WgSymPred::WaitReady`, preserving `r`/`rd` and `exec_sym_dims_wf`.
pub(super) fn exec_set_wait_ready(
    ctx: ScanCtx,
    p: &KernelProgram,
    cur: &ExecWgSymFile,
    pred: Pred,
) -> (out: ExecWgSymFile)
    requires
        exec_sym_dims_wf(ctx, p, *cur),
        (pred.id as int) < cur.p@.len(),
    ensures
        exec_sym_dims_wf(ctx, p, out),
        out@ == (WgSymFile { p: cur@.p.update(pred.id as int, WgSymPred::WaitReady), ..cur@ }),
{
    let mut next = cur.clone_file();
    proof {
        assert(next.r@ == cur@.r && next.rd@ == cur@.rd && next.p@ == cur@.p);
    }
    next.p.set(pred.id as usize, WgSymPred::WaitReady);
    proof {
        lemma_wf_update_p(ctx.lay, ctx.epi_off, cur@, pred.id, WgSymPred::WaitReady);
        assert(next@ == (WgSymFile {
            p: cur@.p.update(pred.id as int, WgSymPred::WaitReady),
            ..cur@
        }));
    }
    next
}

/// `wg_step_sym_inst` preserves register-file dimensions and `wg_sym_file_wf`.
pub(super) proof fn lemma_step_sym_inst_wf(
    ctx: ScanCtx,
    pre: WgSymFile,
    inst: KernelInst,
    post: WgSymFile,
)
    requires
        scan_ctx_wf(ctx),
        wg_sym_file_wf(ctx.lay, ctx.epi_off, pre),
        wg_step_sym_inst(ctx.lay, ctx.epi_off, ctx.c_pid, pre, inst, post),
    ensures
        post.r.len() == pre.r.len() && post.rd.len() == pre.rd.len() && post.p.len() == pre.p.len(),
        wg_sym_file_wf(ctx.lay, ctx.epi_off, post),
{
    let lay = ctx.lay;
    reveal(wg_sym_file_wf);
    reveal(wg_step_sym_u32_alu);
    match inst {
        KernelInst::AddU64Imm { lhs_rd, imm64, .. } => {
            let v = pre.rd[lhs_rd.id as int];
            assert(wg_sym_u64_wf(lay, v));
            if let WgSymU64::GmmaDesc { byte_delta, .. } = v {
                assert(((byte_delta as int) + 16 * (imm64 as int)) % 16 == 0) by (nonlinear_arith)
                    requires
                        (byte_delta as int) % 16 == 0,
                ;
            }
        },
        KernelInst::MulWideU32 { lhs_r, .. } => {
            assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[lhs_r.id as int]));
        },
        KernelInst::AddU64 { rhs_rd, .. } => {
            assert(wg_sym_u64_wf(lay, pre.rd[rhs_rd.id as int]));
        },
        KernelInst::AddU32 { lhs_r, rhs_u32, .. } => {
            assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[lhs_r.id as int]));
            if let U32Operand::Reg { reg } = rhs_u32 {
                assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[reg.id as int]));
            }
        },
        KernelInst::MadLoU32 { a_r, c_r, .. } => {
            assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[a_r.id as int]));
            assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[c_r.id as int]));
        },
        KernelInst::ShlB32 { src_r, .. }
        | KernelInst::ShrU32 { src_r, .. }
        | KernelInst::AndB32 { src_r, .. } => {
            assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[src_r.id as int]));
        },
        KernelInst::XorB32 { lhs_r, rhs_u32, .. } => {
            assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[lhs_r.id as int]));
            if let U32Operand::Reg { reg } = rhs_u32 {
                assert(wg_sym_u32_wf(lay, ctx.epi_off, pre.r[reg.id as int]));
            }
        },
        _ => {},
    }
}

/// Wrapper around `exec_step_sym_inst` ensuring `exec_sym_dims_wf` and opaque `sym_step_rel`.
pub(super) fn exec_step_sym_wf(
    ctx: ScanCtx,
    p: &KernelProgram,
    cur: &ExecWgSymFile,
    inst: &KernelInst,
) -> (out: Option<ExecWgSymFile>)
    requires
        scan_ctx_wf(ctx),
        exec_sym_dims_wf(ctx, p, *cur),
    ensures
        out is Some ==> {
            let next = out->Some_0;
            &&& exec_sym_dims_wf(ctx, p, next)
            &&& sym_step_rel(ctx, cur@, *inst, next@)
        },
{
    let next = exec_step_sym_inst(&ctx.lay, ctx.epi_off, ctx.c_pid, cur, inst)?;
    proof {
        lemma_step_sym_inst_wf(ctx, cur@, *inst, next@);
        reveal(sym_step_rel);
    }
    Some(next)
}

pub(super) fn exec_u32_iter_inv(v: WgSymU32) -> (ok: bool)
    ensures
        ok == wg_sym_u32_iter_inv(v),
{
    match v {
        WgSymU32::LoopK
        | WgSymU32::LoopKNext
        | WgSymU32::RingSlot
        | WgSymU32::RingSlotOff8
        | WgSymU32::RingSlotPlus1
        | WgSymU32::RingSlotAdv
        | WgSymU32::RingParity
        | WgSymU32::RingParityFlip
        | WgSymU32::RingParityAdv
        | WgSymU32::GmmaAddrShr4 { .. }
        | WgSymU32::GmmaAddrLo14 { .. } => false,
        WgSymU32::SmemAddr { slot_stride, .. } => slot_stride == 0,
        _ => true,
    }
}

pub(super) fn exec_u64_iter_inv(v: WgSymU64) -> (ok: bool)
    ensures
        ok == wg_sym_u64_iter_inv(v),
{
    !matches!(v, WgSymU64::GmmaDescLo { .. } | WgSymU64::GmmaDesc { .. })
}

pub(super) fn exec_pred_iter_inv(v: WgSymPred) -> (ok: bool)
    ensures
        ok == wg_sym_pred_iter_inv(v),
{
    !matches!(v, WgSymPred::KCond | WgSymPred::WrapCond | WgSymPred::WaitReady)
}

/// Build loop-header symbolic state from pre-entry state and candidate `(iv_r, slot_r, par_r)`.
pub(super) fn exec_make_loop_hdr(
    ctx: ScanCtx,
    pre: &ExecWgSymFile,
    carries: (u32, u32, u32),
    is_prod: bool,
) -> (out: Option<ExecWgSymFile>)
    requires
        wg_sym_file_wf(ctx.lay, ctx.epi_off, pre@),
    ensures
        out is Some ==> {
            let hdr = out->Some_0;
            &&& hdr.r@.len() == pre.r@.len() && hdr.rd@.len() == pre.rd@.len() && hdr.p@.len()
                == pre.p@.len()
            &&& wg_sym_file_wf(ctx.lay, ctx.epi_off, hdr@)
            &&& wg_loop_entry_ok(pre@, hdr@, is_prod)
        },
{
    let (iv_r, slot_r, par_r) = carries;
    let init_par: u32 = if is_prod {
        1u32
    } else {
        0u32
    };
    if (iv_r as usize) >= pre.r.len() || (slot_r as usize) >= pre.r.len() || (par_r as usize)
        >= pre.r.len() {
        return None;
    }
    if iv_r == slot_r || iv_r == par_r || slot_r == par_r {
        return None;
    }
    if !sym_u32_eq(pre.r[iv_r as usize], WgSymU32::Const(0)) || !sym_u32_eq(
        pre.r[slot_r as usize],
        WgSymU32::Const(0),
    ) || !sym_u32_eq(pre.r[par_r as usize], WgSymU32::Const(init_par)) {
        return None;
    }
    let (nr, nrd, np) = (pre.r.len(), pre.rd.len(), pre.p.len());
    let mut r_out: Vec<WgSymU32> = Vec::with_capacity(nr);
    let mut i: usize = 0;
    while i < nr
        invariant
            0 <= i <= nr == pre.r@.len(),
            r_out@.len() == i,
            (iv_r as int) < nr && (slot_r as int) < nr && (par_r as int) < nr,
            wg_sym_file_wf(ctx.lay, ctx.epi_off, pre@),
            pre.r@[iv_r as int] == WgSymU32::Const(0),
            pre.r@[slot_r as int] == WgSymU32::Const(0),
            pre.r@[par_r as int] == WgSymU32::Const(init_par),
            forall|k: int| 0 <= k < i ==> wg_sym_u32_wf(ctx.lay, ctx.epi_off, #[trigger] r_out@[k]),
            forall|k: int|
                0 <= k < i ==> match #[trigger] r_out@[k] {
                    WgSymU32::Unknown => true,
                    WgSymU32::LoopK => pre.r@[k] == WgSymU32::Const(0),
                    WgSymU32::RingSlot => pre.r@[k] == WgSymU32::Const(0),
                    WgSymU32::RingParity => pre.r@[k] == WgSymU32::Const(init_par),
                    other => pre.r@[k] == other,
                },
        decreases nr - i,
    {
        let v = if i == iv_r as usize {
            WgSymU32::LoopK
        } else if i == slot_r as usize {
            WgSymU32::RingSlot
        } else if i == par_r as usize {
            WgSymU32::RingParity
        } else if exec_u32_iter_inv(pre.r[i]) {
            pre.r[i]
        } else {
            WgSymU32::Unknown
        };
        proof {
            reveal(wg_sym_file_wf);
            assert(pre@.r[i as int] == pre.r@[i as int]);
            assert(wg_sym_u32_wf(ctx.lay, ctx.epi_off, v));
        }
        r_out.push(v);
        i += 1;
    }
    let mut rd_out: Vec<WgSymU64> = Vec::with_capacity(nrd);
    let mut j: usize = 0;
    while j < nrd
        invariant
            0 <= j <= nrd == pre.rd@.len(),
            rd_out@.len() == j,
            wg_sym_file_wf(ctx.lay, ctx.epi_off, pre@),
            forall|k: int|
                0 <= k < j ==> wg_sym_u64_wf(ctx.lay, #[trigger] rd_out@[k]) && (
                rd_out@[k] is Unknown || pre.rd@[k] == rd_out@[k]),
        decreases nrd - j,
    {
        let v = if exec_u64_iter_inv(pre.rd[j]) {
            pre.rd[j]
        } else {
            WgSymU64::Unknown
        };
        proof {
            reveal(wg_sym_file_wf);
            assert(pre@.rd[j as int] == pre.rd@[j as int]);
            assert(wg_sym_u64_wf(ctx.lay, v));
        }
        rd_out.push(v);
        j += 1;
    }
    let mut p_out: Vec<WgSymPred> = Vec::with_capacity(np);
    let mut k: usize = 0;
    while k < np
        invariant
            0 <= k <= np == pre.p@.len(),
            p_out@.len() == k,
            forall|m: int| 0 <= m < k ==> (p_out@[m] is Unknown || pre.p@[m] == p_out@[m]),
        decreases np - k,
    {
        let v = if exec_pred_iter_inv(pre.p[k]) {
            pre.p[k]
        } else {
            WgSymPred::Unknown
        };
        p_out.push(v);
        k += 1;
    }
    let hdr = ExecWgSymFile { r: r_out, rd: rd_out, p: p_out };
    proof {
        reveal(wg_sym_file_wf);
    }
    Some(hdr)
}

/// Verify `wg_loop_backedge_ok(back@, hdr@)`.
pub(super) fn exec_check_loop_backedge(back: &ExecWgSymFile, hdr: &ExecWgSymFile) -> (ok: bool)
    ensures
        ok == wg_loop_backedge_ok(back@, hdr@),
{
    if back.r.len() != hdr.r.len() || back.rd.len() != hdr.rd.len() || back.p.len() != hdr.p.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < hdr.r.len()
        invariant
            0 <= i <= hdr.r@.len(),
            back.r@.len() == hdr.r@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] hdr.r@[k] {
                    WgSymU32::Unknown => true,
                    WgSymU32::LoopK => back.r@[k] == WgSymU32::LoopKNext,
                    WgSymU32::RingSlot => back.r@[k] == WgSymU32::RingSlotAdv,
                    WgSymU32::RingParity => back.r@[k] == WgSymU32::RingParityAdv,
                    other => wg_sym_u32_iter_inv(other) && back.r@[k] == other,
                },
        decreases hdr.r@.len() - i,
    {
        let ok_i = match hdr.r[i] {
            WgSymU32::Unknown => true,
            WgSymU32::LoopK => sym_u32_eq(back.r[i], WgSymU32::LoopKNext),
            WgSymU32::RingSlot => sym_u32_eq(back.r[i], WgSymU32::RingSlotAdv),
            WgSymU32::RingParity => sym_u32_eq(back.r[i], WgSymU32::RingParityAdv),
            other => exec_u32_iter_inv(other) && sym_u32_eq(back.r[i], other),
        };
        if !ok_i {
            return false;
        }
        i += 1;
    }
    let mut j: usize = 0;
    while j < hdr.rd.len()
        invariant
            0 <= j <= hdr.rd@.len(),
            back.rd@.len() == hdr.rd@.len(),
            forall|k: int|
                0 <= k < j ==> hdr.rd@[k] is Unknown || (wg_sym_u64_iter_inv(hdr.rd@[k])
                    && back.rd@[k] == hdr.rd@[k]),
        decreases hdr.rd@.len() - j,
    {
        if !matches!(hdr.rd[j], WgSymU64::Unknown) && !(exec_u64_iter_inv(hdr.rd[j]) && sym_u64_eq(
            back.rd[j],
            hdr.rd[j],
        )) {
            return false;
        }
        j += 1;
    }
    let mut k: usize = 0;
    while k < hdr.p.len()
        invariant
            0 <= k <= hdr.p@.len(),
            back.p@.len() == hdr.p@.len(),
            forall|m: int|
                0 <= m < k ==> hdr.p@[m] is Unknown || (wg_sym_pred_iter_inv(hdr.p@[m])
                    && back.p@[m] == hdr.p@[m]),
        decreases hdr.p@.len() - k,
    {
        if !matches!(hdr.p[k], WgSymPred::Unknown) && !(exec_pred_iter_inv(hdr.p[k]) && sym_pred_eq(
            back.p[k],
            hdr.p[k],
        )) {
            return false;
        }
        k += 1;
    }
    true
}

/// Step straight-line pure instructions `[lo, hi)`, appending `syms[lo..hi]` and returning state at `hi`.
pub(super) fn exec_step_pure_range(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    syms: &mut Vec<ExecWgSymFile>,
    cur_in: ExecWgSymFile,
    range: (usize, usize),
) -> (out: Option<ExecWgSymFile>)
    requires
        scan_ctx_wf(ctx),
        range.0 <= range.1 <= lines@.len(),
        old(syms)@.len() == range.0,
        exec_sym_dims_wf(ctx, p, cur_in),
    ensures
        out is Some ==> {
            let cur_out = out->Some_0;
            &&& final(syms)@.len() == range.1
            &&& exec_sym_dims_wf(ctx, p, cur_out)
            &&& (range.0 == range.1 ==> cur_out@ == cur_in@)
            &&& (range.0 < range.1 ==> final(syms)@[range.0 as int]@ == cur_in@)
            &&& (forall|k: int| 0 <= k < range.0 ==> #[trigger] final(syms)@[k] == old(syms)@[k])
            &&& (forall|k: int|
                range.0 <= k < range.1 ==> exec_sym_dims_wf(ctx, p, #[trigger] final(syms)@[k]))
            &&& (forall|pc: int|
                range.0 <= pc < range.1 ==> match #[trigger] lines@[pc] {
                    FlatPtxLine::Inst { inst } => sym_step_rel(
                        ctx,
                        final(syms)@[pc]@,
                        inst,
                        if pc + 1 == range.1 {
                            cur_out@
                        } else {
                            final(syms)@[pc + 1]@
                        },
                    ),
                    _ => false,
                })
        },
{
    let (lo, hi) = range;
    let mut cur = cur_in;
    let mut pc = lo;
    while pc < hi
        invariant
            scan_ctx_wf(ctx),
            lo <= pc <= hi <= lines@.len(),
            syms@.len() == pc,
            exec_sym_dims_wf(ctx, p, cur),
            pc == lo ==> cur@ == cur_in@,
            pc > lo ==> syms@[lo as int]@ == cur_in@,
            forall|k: int| 0 <= k < lo ==> #[trigger] syms@[k] == old(syms)@[k],
            forall|k: int| lo <= k < pc ==> exec_sym_dims_wf(ctx, p, #[trigger] syms@[k]),
            forall|k: int|
                lo <= k < pc ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst } => sym_step_rel(
                        ctx,
                        syms@[k]@,
                        inst,
                        if k + 1 == pc {
                            cur@
                        } else {
                            syms@[k + 1]@
                        },
                    ),
                    _ => false,
                },
        decreases hi - pc,
    {
        let next = match &lines[pc] {
            FlatPtxLine::Inst { inst } => exec_step_sym_wf(ctx, p, &cur, inst)?,
            _ => return None,
        };
        syms.push(cur);
        cur = next;
        pc += 1;
    }
    Some(cur)
}

} // verus!
