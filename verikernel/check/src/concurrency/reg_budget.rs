//! Verified `setmaxnreg` CTA register-budget conservation and multiple-of-8
//! architectural alignment across `warpgroup_specialize` producer/consumer partitions.
use crate::profile::hw_profile;
use verikernel_model::hardware::*;
use verikernel_model::ir::{FlatPtxLine, KernelInst, KernelProgram, KernelStmt};
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::{CoreLaunch, TargetArch};
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Threads per architectural warpgroup (`4` warps x `32` lanes).
pub const WARPGROUP_THREADS: u32 = 128;

/// Minimum legal per-thread register target accepted by `setmaxnreg`.
pub const SETMAXNREG_MIN: u32 = 24;

/// Maximum legal per-thread register target accepted by `setmaxnreg`.
pub const SETMAXNREG_MAX: u32 = 256;

/// Architectural granularity required for `setmaxnreg` register targets and deltas.
pub const SETMAXNREG_ALIGN: u32 = 8;

/// Register reallocation contract across a `warpgroup_specialize` partition:
/// `producer_wgs` warpgroups release `dec_regs` per thread from `base_regs`, while
/// `consumer_wgs` warpgroups acquire `inc_regs` per thread above `base_regs`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct WarpgroupRegSplit {
    pub target_arch: TargetArch,
    pub producer_wgs: u32,
    pub consumer_wgs: u32,
    pub base_regs: u32,
    pub dec_regs: u32,
    pub inc_regs: u32,
}

/// Verified register targets and aggregate CTA register accounting for one split.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CheckedRegSplit {
    pub producer_regs: u32,
    pub consumer_regs: u32,
    pub initial_cta_regs: u64,
    pub total_cta_regs: u64,
    pub cta_budget: u32,
}

/// Explicit rejection reasons for illegal or imbalanced `setmaxnreg` splits.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RegBudgetError {
    UnsupportedTarget { arch: TargetArch },
    EmptyPartition,
    BlockThreadsExceeded { total_threads: u64, max_threads: u32 },
    UnalignedBase { base_regs: u32 },
    UnalignedDelta { dec_regs: u32, inc_regs: u32 },
    ProducerUnderflow { base_regs: u32, dec_regs: u32 },
    TargetOutOfRange { regs: u32 },
    InitialBudgetExceeded { initial_regs: u64, cta_limit: u32 },
    CtaBudgetExceeded { total_regs: u64, cta_limit: u32 },
    TargetArchMismatch { launch_arch: TargetArch, split_arch: TargetArch },
    MaxNRegMismatch { launch_maxnreg: u32, base_regs: u32 },
    BlockShapeMismatch { launch_threads: u64, split_threads: u64 },
    MismatchedInstruction { expected_regs: u32, expected_is_inc: bool },
    MissingSpecializationPair,
}

/// Architectural per-CTA 32-bit register file ceiling for `arch`.
pub open spec fn spec_cta_reg_budget(arch: TargetArch) -> nat {
    spec_hw_profile(arch).caps.max_regs_per_cta as nat
}

/// Architectural per-CTA thread ceiling for `arch`.
pub open spec fn spec_cta_max_threads(arch: TargetArch) -> nat {
    spec_hw_profile(arch).caps.max_threads_per_cta as nat
}

/// Per-thread `setmaxnreg` target legality (`24 <= regs <= 256` and multiple of `8`).
pub open spec fn spec_setmaxnreg_target_aligned(regs: int) -> bool {
    24 <= regs <= 256 && regs % 8 == 0
}

/// Initial CTA 32-bit register consumption before dynamic `setmaxnreg` reallocation.
pub open spec fn spec_split_initial_cta_regs(s: WarpgroupRegSplit) -> int {
    (((s.producer_wgs as int) + (s.consumer_wgs as int)) * 128) * (s.base_regs as int)
}

/// Post-reallocation CTA 32-bit register consumption across specialized warpgroups:
/// `(producer_wgs * 128) * (base - dec) + (consumer_wgs * 128) * (base + inc)`.
pub open spec fn spec_split_total_cta_regs(s: WarpgroupRegSplit) -> int {
    ((s.producer_wgs as int) * 128) * ((s.base_regs as int) - (s.dec_regs as int)) + ((
    s.consumer_wgs as int) * 128) * ((s.base_regs as int) + (s.inc_regs as int))
}

/// Complete architectural soundness condition for a warpgroup register reallocation split.
pub open spec fn spec_warpgroup_reg_split_valid(s: WarpgroupRegSplit) -> bool {
    &&& s.target_arch.spec_supports_setmaxnreg()
    &&& spec_hw_profile(s.target_arch).caps.supports_setmaxnreg
    &&& s.producer_wgs >= 1 && s.consumer_wgs >= 1
    &&& ((s.producer_wgs as int) + (s.consumer_wgs as int)) * 128 <= (spec_cta_max_threads(
        s.target_arch,
    ) as int)
    &&& s.base_regs % 8 == 0 && s.dec_regs % 8 == 0 && s.inc_regs % 8 == 0
    &&& s.dec_regs < s.base_regs
    &&& spec_setmaxnreg_target_aligned((s.base_regs as int) - (s.dec_regs as int))
    &&& spec_setmaxnreg_target_aligned((s.base_regs as int) + (s.inc_regs as int))
    &&& spec_split_initial_cta_regs(s) <= (spec_cta_reg_budget(s.target_arch) as int)
    &&& spec_split_total_cta_regs(s) <= (spec_cta_reg_budget(s.target_arch) as int)
}

/// Soundness of binding a split to a launch declaration and its paired
/// `SetMaxNReg { is_inc: false }` / `SetMaxNReg { is_inc: true }` instructions.
pub open spec fn spec_setmaxnreg_pair_valid(
    launch: &CoreLaunch,
    s: WarpgroupRegSplit,
    dec_inst: KernelInst,
    inc_inst: KernelInst,
) -> bool {
    &&& launch.target_arch == s.target_arch
    &&& match launch.maxnreg {
        Some(limit) => limit == s.base_regs,
        None => true,
    }
    &&& (launch.block[0] as int) * (launch.block[1] as int) * (launch.block[2] as int) == ((
    s.producer_wgs as int) + (s.consumer_wgs as int)) * 128
    &&& spec_warpgroup_reg_split_valid(s)
    &&& dec_inst == (KernelInst::SetMaxNReg {
        regs: ((s.base_regs as int) - (s.dec_regs as int)) as u32,
        is_inc: false,
    })
    &&& inc_inst == (KernelInst::SetMaxNReg {
        regs: ((s.base_regs as int) + (s.inc_regs as int)) as u32,
        is_inc: true,
    })
    &&& inst_launch_bound(launch, dec_inst)
    &&& inst_launch_bound(launch, inc_inst)
    &&& async_tma_opcode(dec_inst)
    &&& async_tma_opcode(inc_inst)
}

/// Multiple-of-8 alignment on `base`, `dec`, and `inc` is preserved by both `base - dec` and `base + inc`.
pub proof fn lemma_aligned_split_preserves_mod8(base: int, dec: int, inc: int)
    requires
        base % 8 == 0,
        dec % 8 == 0,
        inc % 8 == 0,
    ensures
        (base - dec) % 8 == 0,
        (base + inc) % 8 == 0,
{
    assert((base - dec) % 8 == 0 && (base + inc) % 8 == 0) by (nonlinear_arith)
        requires
            base == 8 * (base / 8),
            dec == 8 * (dec / 8),
            inc == 8 * (inc / 8),
    ;
}

/// Exact register-file conservation: `consumer_wgs * inc <= producer_wgs * dec` implies
/// post-reallocation CTA register consumption never exceeds the initial launch budget.
pub proof fn lemma_net_neutral_reallocation_conserves_budget(s: WarpgroupRegSplit)
    requires
        (s.consumer_wgs as int) * (s.inc_regs as int) <= (s.producer_wgs as int) * (
        s.dec_regs as int),
    ensures
        spec_split_total_cta_regs(s) <= spec_split_initial_cta_regs(s),
{
    let (pw, cw, b, d, i) = (
        s.producer_wgs as int,
        s.consumer_wgs as int,
        s.base_regs as int,
        s.dec_regs as int,
        s.inc_regs as int,
    );
    assert((pw * 128) * (b - d) + (cw * 128) * (b + i) <= ((pw + cw) * 128) * b)
        by (nonlinear_arith)
        requires
            cw * i <= pw * d,
    ;
}

/// Any split whose warpgroup-weighted per-thread sum exceeds `cta_reg_budget / 128`
/// (`512` on Hopper and Blackwell) violates CTA register-file conservation.
pub proof fn lemma_overallocated_split_violates_cta_budget(s: WarpgroupRegSplit)
    requires
        (s.producer_wgs as int) * ((s.base_regs as int) - (s.dec_regs as int)) + (
        s.consumer_wgs as int) * ((s.base_regs as int) + (s.inc_regs as int)) > (
        spec_cta_reg_budget(s.target_arch) as int) / 128,
        (spec_cta_reg_budget(s.target_arch) as int) % 128 == 0,
    ensures
        spec_split_total_cta_regs(s) > (spec_cta_reg_budget(s.target_arch) as int),
        !spec_warpgroup_reg_split_valid(s),
{
    let (pw, cw) = (s.producer_wgs as int, s.consumer_wgs as int);
    let (pr, cr) = (
        (s.base_regs as int) - (s.dec_regs as int),
        (s.base_regs as int) + (s.inc_regs as int),
    );
    let budget = spec_cta_reg_budget(s.target_arch) as int;
    assert((pw * 128) * pr + (cw * 128) * cr > budget) by (nonlinear_arith)
        requires
            budget == 128 * (budget / 128),
            pw * pr + cw * cr > budget / 128,
    ;
}

/// Bridges a valid `WarpgroupRegSplit` and matching `SetMaxNReg` instructions directly
/// to the declarative model's `inst_launch_bound` and `async_tma_opcode` predicates.
pub proof fn lemma_setmaxnreg_pair_satisfies_model_bounds(
    launch: &CoreLaunch,
    s: WarpgroupRegSplit,
    dec_inst: KernelInst,
    inc_inst: KernelInst,
)
    requires
        launch.target_arch == s.target_arch,
        spec_warpgroup_reg_split_valid(s),
        dec_inst == (KernelInst::SetMaxNReg {
            regs: ((s.base_regs as int) - (s.dec_regs as int)) as u32,
            is_inc: false,
        }),
        inc_inst == (KernelInst::SetMaxNReg {
            regs: ((s.base_regs as int) + (s.inc_regs as int)) as u32,
            is_inc: true,
        }),
    ensures
        inst_launch_bound(launch, dec_inst),
        inst_launch_bound(launch, inc_inst),
        async_tma_opcode(dec_inst),
        async_tma_opcode(inc_inst),
{
}

/// Sequential reallocation register-cap map produced by producer warpgroups `0..dec_done`
/// executing `setmaxnreg.dec(base - dec)` followed by consumer warpgroups
/// `producer_wgs..producer_wgs + inc_done` executing `setmaxnreg.inc(base + inc)`.
pub open spec fn spec_reallocation_cap(s: WarpgroupRegSplit, dec_done: nat, inc_done: nat) -> Map<
    nat,
    nat,
>
    decreases dec_done + inc_done,
{
    let pw = s.producer_wgs as nat;
    let base = s.base_regs as nat;
    if inc_done > 0 {
        spec_reallocation_cap(s, dec_done, (inc_done - 1) as nat).insert(
            pw + (inc_done - 1) as nat,
            base + (s.inc_regs as nat),
        )
    } else if dec_done > 0 {
        spec_reallocation_cap(s, (dec_done - 1) as nat, 0).insert(
            (dec_done - 1) as nat,
            (base - (s.dec_regs as nat)) as nat,
        )
    } else {
        Map::empty()
    }
}

proof fn lemma_cta_wg_reg_sum_ext(c1: Map<nat, nat>, c2: Map<nat, nat>, n_wgs: nat, base: nat)
    requires
        forall|k: nat| k < n_wgs ==> spec_wg_regs(c1, k, base) == spec_wg_regs(c2, k, base),
    ensures
        spec_cta_wg_reg_sum(c1, n_wgs, base) == spec_cta_wg_reg_sum(c2, n_wgs, base),
    decreases n_wgs,
{
    reveal(spec_cta_wg_reg_sum);
    if n_wgs > 0 {
        lemma_cta_wg_reg_sum_ext(c1, c2, (n_wgs - 1) as nat, base);
    }
}

proof fn lemma_cta_wg_reg_sum_insert(cap: Map<nat, nat>, n_wgs: nat, base: nat, g: nat, r: nat)
    requires
        g < n_wgs,
    ensures
        spec_cta_wg_reg_sum(cap.insert(g, r), n_wgs, base) + 128 * spec_wg_regs(cap, g, base)
            == spec_cta_wg_reg_sum(cap, n_wgs, base) + 128 * r,
    decreases n_wgs,
{
    reveal(spec_cta_wg_reg_sum);
    reveal(spec_wg_regs);
    let prev = (n_wgs - 1) as nat;
    if g == prev {
        lemma_cta_wg_reg_sum_ext(cap.insert(g, r), cap, prev, base);
    } else {
        lemma_cta_wg_reg_sum_insert(cap, prev, base, g, r);
    }
}

proof fn lemma_cta_wg_reg_sum_ge_base(cap: Map<nat, nat>, n_wgs: nat, base: nat)
    requires
        forall|k: nat| k < n_wgs ==> spec_wg_regs(cap, k, base) >= base,
    ensures
        spec_cta_wg_reg_sum(cap, n_wgs, base) >= n_wgs * 128 * base,
        (forall|k: nat| k < n_wgs ==> spec_wg_regs(cap, k, base) == base) ==> spec_cta_wg_reg_sum(
            cap,
            n_wgs,
            base,
        ) == n_wgs * 128 * base,
    decreases n_wgs,
{
    reveal_with_fuel(spec_cta_wg_reg_sum, 2);
    if n_wgs > 0 {
        let prev = (n_wgs - 1) as nat;
        lemma_cta_wg_reg_sum_ge_base(cap, prev, base);
        assert(spec_wg_regs(cap, prev, base) >= base);
        if forall|k: nat| k < n_wgs ==> spec_wg_regs(cap, k, base) == base {
            assert(spec_wg_regs(cap, prev, base) == base);
            assert(forall|k: nat| k < prev ==> spec_wg_regs(cap, k, base) == base);
        }
        assert(n_wgs * 128 * base == 128 * base + prev * 128 * base) by (nonlinear_arith)
            requires
                n_wgs == prev + 1,
        ;
    } else {
        assert(0nat * 128 * base == 0nat) by (nonlinear_arith);
    }
}

proof fn lemma_reallocation_cap_dom(s: WarpgroupRegSplit, dec_done: nat, inc_done: nat, g: nat)
    requires
        dec_done <= s.producer_wgs as nat,
    ensures
        spec_reallocation_cap(s, dec_done, inc_done).dom().contains(g) <==> (g < dec_done || ((
        s.producer_wgs as nat) <= g && g < (s.producer_wgs as nat) + inc_done)),
    decreases dec_done + inc_done,
{
    if inc_done > 0 {
        lemma_reallocation_cap_dom(s, dec_done, (inc_done - 1) as nat, g);
    } else if dec_done > 0 {
        lemma_reallocation_cap_dom(s, (dec_done - 1) as nat, 0, g);
    }
}

/// Bridge theorem (a): under any valid net-neutral `WarpgroupRegSplit` (`consumer_wgs * inc
/// <= producer_wgs * dec`), every step of the producer-decrease -> consumer-increase
/// reallocation sequence satisfies exact CTA pool accounting and both dynamic
/// `cta_step_warpgroup` pool bounds (`spec_cta_wg_reg_sum <= min(n_wgs * 128 * base, max_regs_per_cta)`).
pub proof fn lemma_valid_reg_split_conserves_cta_step_pool(
    s: WarpgroupRegSplit,
    dec_done: nat,
    inc_done: nat,
)
    requires
        spec_warpgroup_reg_split_valid(s),
        (s.consumer_wgs as nat) * (s.inc_regs as nat) <= (s.producer_wgs as nat) * (
        s.dec_regs as nat),
        dec_done <= s.producer_wgs as nat,
        inc_done <= s.consumer_wgs as nat,
        inc_done > 0 ==> dec_done == s.producer_wgs as nat,
    ensures
        ({
            let n_wgs = (s.producer_wgs as nat) + (s.consumer_wgs as nat);
            let base = s.base_regs as nat;
            let cap = spec_reallocation_cap(s, dec_done, inc_done);
            let sum = spec_cta_wg_reg_sum(cap, n_wgs, base);
            &&& sum + 128 * dec_done * (s.dec_regs as nat) == n_wgs * 128 * base + 128 * inc_done
                * (s.inc_regs as nat)
            &&& sum <= n_wgs * 128 * base
            &&& sum <= spec_cta_reg_budget(s.target_arch)
            &&& (dec_done == s.producer_wgs as nat && inc_done == s.consumer_wgs as nat ==> sum
                == spec_split_total_cta_regs(s) as nat)
        }),
    decreases dec_done + inc_done,
{
    let n_wgs = (s.producer_wgs as nat) + (s.consumer_wgs as nat);
    let base = s.base_regs as nat;
    let pw = s.producer_wgs as nat;
    let cw = s.consumer_wgs as nat;
    let d = s.dec_regs as nat;
    let i = s.inc_regs as nat;
    if inc_done > 0 {
        let p_inc = (inc_done - 1) as nat;
        let g = pw + p_inc;
        lemma_valid_reg_split_conserves_cta_step_pool(s, dec_done, p_inc);
        lemma_reallocation_cap_dom(s, dec_done, p_inc, g);
        let prev_cap = spec_reallocation_cap(s, dec_done, p_inc);
        assert(!prev_cap.dom().contains(g));
        reveal(spec_wg_regs);
        lemma_cta_wg_reg_sum_insert(prev_cap, n_wgs, base, g, base + i);
        assert(128 * inc_done * i == 128 * p_inc * i + 128 * i) by (nonlinear_arith)
            requires
                inc_done == p_inc + 1,
        ;
        assert(128 * (base + i) == 128 * base + 128 * i) by (nonlinear_arith);
    } else if dec_done > 0 {
        let p_dec = (dec_done - 1) as nat;
        lemma_valid_reg_split_conserves_cta_step_pool(s, p_dec, 0);
        lemma_reallocation_cap_dom(s, p_dec, 0, p_dec);
        let prev_cap = spec_reallocation_cap(s, p_dec, 0);
        assert(!prev_cap.dom().contains(p_dec));
        reveal(spec_wg_regs);
        lemma_cta_wg_reg_sum_insert(prev_cap, n_wgs, base, p_dec, (base - d) as nat);
        assert(128 * dec_done * d == 128 * p_dec * d + 128 * d) by (nonlinear_arith)
            requires
                dec_done == p_dec + 1,
        ;
        assert(128 * ((base - d) as nat) + 128 * d == 128 * base) by (nonlinear_arith)
            requires
                d < base,
        ;
    } else {
        reveal(spec_wg_regs);
        assert(forall|k: nat| k < n_wgs ==> spec_wg_regs(Map::empty(), k, base) == base);
        lemma_cta_wg_reg_sum_ge_base(Map::empty(), n_wgs, base);
        assert(128 * 0nat * d == 0nat && 128 * 0nat * i == 0nat) by (nonlinear_arith);
    }
    assert(n_wgs * 128 * base == ((pw + cw) * 128) * base) by (nonlinear_arith)
        requires
            n_wgs == pw + cw,
    ;
    assert(128 * inc_done * i <= 128 * dec_done * d) by (nonlinear_arith)
        requires
            cw * i <= pw * d,
            inc_done <= cw,
            inc_done > 0 ==> dec_done == pw,
    ;
    if dec_done == pw && inc_done == cw {
        assert((pw * 128) * ((base - d) as nat) + (cw * 128) * (base + i) + 128 * pw * d == n_wgs
            * 128 * base + 128 * cw * i) by (nonlinear_arith)
            requires
                n_wgs == pw + cw,
                d < base,
        ;
    }
}

/// Bridge theorem (b) -- formal deadlock witness: executing `SetMaxNReg { regs, is_inc: true }`
/// with `regs > base` when no warpgroup has decreased below `base` violates CTA register pool
/// conservation (`spec_cta_wg_reg_sum > n_wgs * 128 * base`) and is strictly blocked in the
/// declarative TCB (`!cta_step_warpgroup`).
pub proof fn lemma_unreleased_inc_blocks_cta_step_warpgroup(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    g: nat,
    pc: nat,
    regs: u32,
    base: u32,
)
    requires
        l.maxnreg == Some(base),
        pre.threads.len() % 128 == 0,
        g < pre.threads.len() / 128,
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetMaxNReg { regs, is_inc: true },
        }),
        regs > base,
        forall|k: nat|
            k < pre.threads.len() / 128 ==> spec_wg_regs(pre.wg_reg_cap, k, base as nat) >= (
            base as nat),
    ensures
        spec_cta_wg_reg_sum(
            pre.wg_reg_cap.insert(g, regs as nat),
            (pre.threads.len() / 128) as nat,
            base as nat,
        ) > ((pre.threads.len() / 128) as nat) * 128 * (base as nat),
        !cta_step_warpgroup(l, svc, c, place, lines, pre, post, g as int, pc),
{
    let n_wgs = (pre.threads.len() / 128) as nat;
    let cap_rest = pre.wg_reg_cap.insert(g, base as nat);
    reveal(spec_wg_regs);
    lemma_cta_wg_reg_sum_insert(pre.wg_reg_cap, n_wgs, base as nat, g, regs as nat);
    lemma_cta_wg_reg_sum_insert(pre.wg_reg_cap, n_wgs, base as nat, g, base as nat);
    assert forall|k: nat| k < n_wgs implies spec_wg_regs(cap_rest, k, base as nat) >= (
    base as nat) by {
        if k != g {
            assert(spec_wg_regs(pre.wg_reg_cap, k, base as nat) >= (base as nat));
        }
    };
    lemma_cta_wg_reg_sum_ge_base(cap_rest, n_wgs, base as nat);
    assert(128 * (regs as nat) > 128 * (base as nat)) by (nonlinear_arith)
        requires
            regs > base,
    ;
    reveal(cta_step_warpgroup);
    reveal(spec_setmaxnreg_pre_ok);
}

/// Verified executable checker for `setmaxnreg` CTA register-budget conservation
/// and multiple-of-8 architectural alignment across `warpgroup_specialize`.
pub fn check_warpgroup_reg_split(s: &WarpgroupRegSplit) -> (res: Result<
    CheckedRegSplit,
    RegBudgetError,
>)
    ensures
        res is Ok <==> spec_warpgroup_reg_split_valid(*s),
        res is Ok ==> {
            let out = res->Ok_0;
            &&& (out.producer_regs as int) == (s.base_regs as int) - (s.dec_regs as int)
            &&& (out.consumer_regs as int) == (s.base_regs as int) + (s.inc_regs as int)
            &&& (out.initial_cta_regs as int) == spec_split_initial_cta_regs(*s)
            &&& (out.total_cta_regs as int) == spec_split_total_cta_regs(*s)
            &&& (out.cta_budget as nat) == spec_cta_reg_budget(s.target_arch)
            &&& out.total_cta_regs <= (out.cta_budget as u64)
        },
{
    let hw = hw_profile(s.target_arch);
    if !hw.caps.supports_setmaxnreg {
        return Err(RegBudgetError::UnsupportedTarget { arch: s.target_arch });
    }
    if s.producer_wgs == 0 || s.consumer_wgs == 0 {
        return Err(RegBudgetError::EmptyPartition);
    }
    let total_wgs: u64 = (s.producer_wgs as u64) + (s.consumer_wgs as u64);
    let total_threads: u64 = total_wgs * (WARPGROUP_THREADS as u64);
    if total_threads > (hw.caps.max_threads_per_cta as u64) {
        return Err(
            RegBudgetError::BlockThreadsExceeded {
                total_threads,
                max_threads: hw.caps.max_threads_per_cta,
            },
        );
    }
    if s.base_regs % SETMAXNREG_ALIGN != 0 {
        return Err(RegBudgetError::UnalignedBase { base_regs: s.base_regs });
    }
    if s.dec_regs % SETMAXNREG_ALIGN != 0 || s.inc_regs % SETMAXNREG_ALIGN != 0 {
        return Err(RegBudgetError::UnalignedDelta { dec_regs: s.dec_regs, inc_regs: s.inc_regs });
    }
    if s.dec_regs >= s.base_regs {
        return Err(
            RegBudgetError::ProducerUnderflow { base_regs: s.base_regs, dec_regs: s.dec_regs },
        );
    }
    let producer_regs: u32 = s.base_regs - s.dec_regs;
    if producer_regs < SETMAXNREG_MIN {
        return Err(RegBudgetError::TargetOutOfRange { regs: producer_regs });
    }
    if producer_regs > SETMAXNREG_MAX {
        return Err(RegBudgetError::TargetOutOfRange { regs: producer_regs });
    }
    let consumer_regs_u64: u64 = (s.base_regs as u64) + (s.inc_regs as u64);
    if consumer_regs_u64 < (SETMAXNREG_MIN as u64) || consumer_regs_u64 > (SETMAXNREG_MAX as u64) {
        let clamped: u32 = if consumer_regs_u64 > (u32::MAX as u64) {
            u32::MAX
        } else {
            consumer_regs_u64 as u32
        };
        return Err(RegBudgetError::TargetOutOfRange { regs: clamped });
    }
    let consumer_regs: u32 = consumer_regs_u64 as u32;
    proof {
        lemma_aligned_split_preserves_mod8(
            s.base_regs as int,
            s.dec_regs as int,
            s.inc_regs as int,
        );
        assert((total_threads as int) * (s.base_regs as int) <= 1024 * (u32::MAX as int))
            by (nonlinear_arith)
            requires
                (total_threads as int) <= 1024,
                0 <= (s.base_regs as int) <= (u32::MAX as int),
        ;
    }
    let initial_cta_regs: u64 = total_threads * (s.base_regs as u64);
    let cta_budget: u32 = hw.caps.max_regs_per_cta;
    if initial_cta_regs > (cta_budget as u64) {
        return Err(
            RegBudgetError::InitialBudgetExceeded {
                initial_regs: initial_cta_regs,
                cta_limit: cta_budget,
            },
        );
    }
    let prod_threads: u64 = (s.producer_wgs as u64) * (WARPGROUP_THREADS as u64);
    let cons_threads: u64 = (s.consumer_wgs as u64) * (WARPGROUP_THREADS as u64);
    proof {
        assert((prod_threads as int) * (producer_regs as int) <= 1024 * 256) by (nonlinear_arith)
            requires
                0 <= (prod_threads as int) <= 1024,
                0 <= (producer_regs as int) <= 256,
        ;
        assert((cons_threads as int) * (consumer_regs as int) <= 1024 * 256) by (nonlinear_arith)
            requires
                0 <= (cons_threads as int) <= 1024,
                0 <= (consumer_regs as int) <= 256,
        ;
    }
    let total_cta_regs: u64 = prod_threads * (producer_regs as u64) + cons_threads * (
    consumer_regs as u64);
    if total_cta_regs > (cta_budget as u64) {
        return Err(
            RegBudgetError::CtaBudgetExceeded { total_regs: total_cta_regs, cta_limit: cta_budget },
        );
    }
    Ok(
        CheckedRegSplit {
            producer_regs,
            consumer_regs,
            initial_cta_regs,
            total_cta_regs,
            cta_budget,
        },
    )
}

fn target_arch_eq(a: TargetArch, b: TargetArch) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (TargetArch::Sm90, TargetArch::Sm90)
            | (TargetArch::Sm90a, TargetArch::Sm90a)
            | (TargetArch::Sm120, TargetArch::Sm120)
            | (TargetArch::Sm120a, TargetArch::Sm120a)
    )
}

/// Verified checker binding a `WarpgroupRegSplit` to a `CoreLaunch` and concrete
/// producer `SetMaxNReg { is_inc: false }` / consumer `SetMaxNReg { is_inc: true }` instructions.
pub fn check_warpgroup_reg_split_with_insts(
    launch: &CoreLaunch,
    s: &WarpgroupRegSplit,
    dec_inst: &KernelInst,
    inc_inst: &KernelInst,
) -> (res: Result<CheckedRegSplit, RegBudgetError>)
    ensures
        res is Ok <==> spec_setmaxnreg_pair_valid(launch, *s, *dec_inst, *inc_inst),
        res is Ok ==> res->Ok_0.producer_regs == dec_inst->SetMaxNReg_regs
            && res->Ok_0.consumer_regs == inc_inst->SetMaxNReg_regs,
{
    if !target_arch_eq(launch.target_arch, s.target_arch) {
        return Err(
            RegBudgetError::TargetArchMismatch {
                launch_arch: launch.target_arch,
                split_arch: s.target_arch,
            },
        );
    }
    if let Some(limit) = launch.maxnreg {
        if limit != s.base_regs {
            return Err(
                RegBudgetError::MaxNRegMismatch { launch_maxnreg: limit, base_regs: s.base_regs },
            );
        }
    }
    let checked = check_warpgroup_reg_split(s)?;
    let split_threads: u64 = ((s.producer_wgs as u64) + (s.consumer_wgs as u64)) * (
    WARPGROUP_THREADS as u64);
    if launch.block[0] == 0 || launch.block[1] == 0 || launch.block[2] == 0 {
        proof {
            assert((launch.block[0] as int) * (launch.block[1] as int) * (launch.block[2] as int)
                == 0) by (nonlinear_arith)
                requires
                    launch.block[0] == 0 || launch.block[1] == 0 || launch.block[2] == 0,
            ;
        }
        return Err(RegBudgetError::BlockShapeMismatch { launch_threads: 0, split_threads });
    }
    let bx: u64 = launch.block[0] as u64;
    let by: u64 = launch.block[1] as u64;
    let bz: u64 = launch.block[2] as u64;
    proof {
        assert((bx as int) * (by as int) <= (u64::MAX as int)) by (nonlinear_arith)
            requires
                0 <= (bx as int) <= (u32::MAX as int),
                0 <= (by as int) <= (u32::MAX as int),
        ;
    }
    let bxy: u64 = bx * by;
    let launch_threads: u64 = match bxy.checked_mul(bz) {
        Some(v) => v,
        None => {
            proof {
                assert((bx as int) * (by as int) * (bz as int) > (u64::MAX as int))
                    by (nonlinear_arith)
                    requires
                        (bx as int) * (by as int) == (bxy as int),
                        (bxy as int) * (bz as int) > (u64::MAX as int),
                ;
            }
            return Err(
                RegBudgetError::BlockShapeMismatch { launch_threads: u64::MAX, split_threads },
            );
        },
    };
    proof {
        assert((bx as int) * (by as int) * (bz as int) == (launch_threads as int))
            by (nonlinear_arith)
            requires
                (bx as int) * (by as int) == (bxy as int),
                (bxy as int) * (bz as int) == (launch_threads as int),
        ;
    }
    if launch_threads != split_threads {
        return Err(RegBudgetError::BlockShapeMismatch { launch_threads, split_threads });
    }
    match dec_inst {
        KernelInst::SetMaxNReg { regs, is_inc } if *regs == checked.producer_regs && !*is_inc => {},
        _ => {
            return Err(
                RegBudgetError::MismatchedInstruction {
                    expected_regs: checked.producer_regs,
                    expected_is_inc: false,
                },
            );
        },
    }
    match inc_inst {
        KernelInst::SetMaxNReg { regs, is_inc } if *regs == checked.consumer_regs && *is_inc => {},
        _ => {
            return Err(
                RegBudgetError::MismatchedInstruction {
                    expected_regs: checked.consumer_regs,
                    expected_is_inc: true,
                },
            );
        },
    }
    proof {
        lemma_setmaxnreg_pair_satisfies_model_bounds(launch, *s, *dec_inst, *inc_inst);
    }
    Ok(checked)
}

fn find_setmaxnreg_in_stmts(stmts: &[KernelStmt], want_inc: bool) -> (res: Option<u32>) {
    let mut i: usize = 0;
    while i < stmts.len()
        invariant
            0 <= i <= stmts@.len(),
        decreases stmts@.len() - i,
    {
        if let KernelStmt::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc }, .. } = &stmts[i] {
            if *is_inc == want_inc {
                return Some(*regs);
            }
        }
        i += 1;
    }
    None
}

/// Extract the first `warpgroup_specialize` (`KernelStmt::If`) branch pair whose
/// producer arm executes `SetMaxNReg { is_inc: false }` and whose consumer arm
/// executes `SetMaxNReg { is_inc: true }`.
pub fn extract_warpgroup_specialize_setmaxnreg(stmts: &[KernelStmt]) -> (res: Option<
    (KernelInst, KernelInst),
>)
    ensures
        res is Some ==> {
            let (d, inc) = res->Some_0;
            &&& d is SetMaxNReg && !d->SetMaxNReg_is_inc
            &&& inc is SetMaxNReg && inc->SetMaxNReg_is_inc
        },
{
    let mut i: usize = 0;
    while i < stmts.len()
        invariant
            0 <= i <= stmts@.len(),
        decreases stmts@.len() - i,
    {
        if let KernelStmt::If { then_body, else_body, .. } = &stmts[i] {
            if let (Some(dec_regs), Some(inc_regs)) = (
                find_setmaxnreg_in_stmts(then_body.as_slice(), false),
                find_setmaxnreg_in_stmts(else_body.as_slice(), true),
            ) {
                return Some(
                    (
                        KernelInst::SetMaxNReg { regs: dec_regs, is_inc: false },
                        KernelInst::SetMaxNReg { regs: inc_regs, is_inc: true },
                    ),
                );
            }
        }
        i += 1;
    }
    None
}

/// End-to-end verified checker extracting `SetMaxNReg` targets from a structured
/// `warpgroup_specialize` `KernelProgram` and proving CTA register-budget conservation
/// against `launch`.
pub fn check_specialized_program_reg_budget(
    launch: &CoreLaunch,
    prog: &KernelProgram,
    producer_wgs: u32,
    consumer_wgs: u32,
    base_regs: u32,
) -> (res: Result<CheckedRegSplit, RegBudgetError>)
    ensures
        res is Ok ==> exists|dec_inst: KernelInst, inc_inst: KernelInst, s: WarpgroupRegSplit|
            spec_setmaxnreg_pair_valid(launch, s, dec_inst, inc_inst) && s.producer_wgs
                == producer_wgs && s.consumer_wgs == consumer_wgs && s.base_regs == base_regs
                && res->Ok_0.producer_regs == dec_inst->SetMaxNReg_regs && res->Ok_0.consumer_regs
                == inc_inst->SetMaxNReg_regs,
{
    let Some((dec_inst, inc_inst)) = extract_warpgroup_specialize_setmaxnreg(
        prog.body.as_slice(),
    ) else {
        return Err(RegBudgetError::MissingSpecializationPair);
    };
    let (prod_target, cons_target) = match (&dec_inst, &inc_inst) {
        (
            KernelInst::SetMaxNReg { regs: pr, is_inc: false },
            KernelInst::SetMaxNReg { regs: cr, is_inc: true },
        ) => (*pr, *cr),
        _ => return Err(RegBudgetError::MissingSpecializationPair),
    };
    if prod_target >= base_regs {
        return Err(RegBudgetError::ProducerUnderflow { base_regs, dec_regs: prod_target });
    }
    if cons_target < base_regs {
        return Err(RegBudgetError::TargetOutOfRange { regs: cons_target });
    }
    let split = WarpgroupRegSplit {
        target_arch: launch.target_arch,
        producer_wgs,
        consumer_wgs,
        base_regs,
        dec_regs: base_regs - prod_target,
        inc_regs: cons_target - base_regs,
    };
    let checked = check_warpgroup_reg_split_with_insts(launch, &split, &dec_inst, &inc_inst)?;
    proof {
        assert(spec_setmaxnreg_pair_valid(launch, split, dec_inst, inc_inst));
    }
    Ok(checked)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::Pred;
    use verikernel_model::launch::DimExpr;

    fn test_launch(arch: TargetArch, block_x: u32, maxnreg: Option<u32>) -> CoreLaunch {
        CoreLaunch {
            entry_name: b"specialized_cta".to_vec(),
            target_arch: arch,
            grid: [DimExpr::Const { val: 1 }; 3],
            block: [block_x, 1, 1],
            maxnreg,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    fn specialized_program(prod_regs: u32, cons_regs: u32) -> KernelProgram {
        let dec = KernelInst::SetMaxNReg {
            regs: prod_regs,
            is_inc: false,
        };
        let inc = KernelInst::SetMaxNReg {
            regs: cons_regs,
            is_inc: true,
        };
        KernelProgram {
            reg_p_count: 2,
            reg_h_count: 0,
            reg_r_count: 4,
            reg_rd_count: 0,
            reg_f_count: 0,
            body: vec![KernelStmt::If {
                site_id: 1,
                cond: Pred { id: 0 },
                then_body: vec![KernelStmt::Inst {
                    site_id: 2,
                    inst: dec,
                }],
                else_body: vec![KernelStmt::Inst {
                    site_id: 3,
                    inst: inc,
                }],
            }],
        }
    }

    fn make_split(a: TargetArch, pw: u32, cw: u32, b: u32, d: u32, i: u32) -> WarpgroupRegSplit {
        WarpgroupRegSplit {
            target_arch: a,
            producer_wgs: pw,
            consumer_wgs: cw,
            base_regs: b,
            dec_regs: d,
            inc_regs: i,
        }
    }

    #[test]
    fn valid_hopper_and_blackwell_warpgroup_register_splits() {
        for arch in [TargetArch::Sm90a, TargetArch::Sm120a] {
            let checked = check_warpgroup_reg_split(&make_split(arch, 1, 2, 168, 128, 64))
                .expect("valid 3-WG split");
            assert_eq!(
                checked,
                CheckedRegSplit {
                    producer_regs: 40,
                    consumer_regs: 232,
                    initial_cta_regs: 64_512,
                    total_cta_regs: 64_512,
                    cta_budget: 65_536,
                }
            );
            let prog = specialized_program(40, 232);
            for maxnreg in [None, Some(168)] {
                let launch = test_launch(arch, 384, maxnreg);
                assert_eq!(
                    check_specialized_program_reg_budget(&launch, &prog, 1, 2, 168),
                    Ok(checked)
                );
            }
        }
        assert_eq!(
            check_warpgroup_reg_split(&make_split(TargetArch::Sm90a, 1, 3, 128, 96, 32))
                .expect("exact 65,536 ceiling")
                .total_cta_regs,
            65_536
        );
        let two_ok = check_warpgroup_reg_split(&make_split(TargetArch::Sm120a, 1, 1, 168, 128, 88))
            .expect("2-WG split");
        assert_eq!((two_ok.producer_regs, two_ok.consumer_regs), (40, 256));
    }

    #[test]
    fn rejects_unsupported_targets_imbalanced_budgets_and_unaligned_splits() {
        use RegBudgetError::*;
        use TargetArch::*;
        let chk = |a, pw, cw, b, d, i, e| {
            assert_eq!(
                check_warpgroup_reg_split(&make_split(a, pw, cw, b, d, i)),
                Err(e)
            );
        };
        chk(Sm90, 1, 2, 168, 128, 64, UnsupportedTarget { arch: Sm90 });
        chk(Sm120, 1, 2, 168, 128, 64, UnsupportedTarget { arch: Sm120 });
        let over = CtaBudgetExceeded {
            total_regs: 66_560,
            cta_limit: 65_536,
        };
        chk(Sm90a, 1, 2, 168, 128, 72, over);
        chk(Sm90a, 1, 2, 170, 128, 64, UnalignedBase { base_regs: 170 });
        chk(
            Sm120a,
            1,
            2,
            168,
            124,
            64,
            UnalignedDelta {
                dec_regs: 124,
                inc_regs: 64,
            },
        );
        chk(Sm90a, 1, 1, 128, 112, 32, TargetOutOfRange { regs: 16 });
        chk(Sm90a, 1, 1, 168, 128, 96, TargetOutOfRange { regs: 264 });
        chk(
            Sm90a,
            1,
            1,
            64,
            64,
            32,
            ProducerUnderflow {
                base_regs: 64,
                dec_regs: 64,
            },
        );
        chk(Sm90a, 0, 2, 128, 64, 32, EmptyPartition);
        let too_many = BlockThreadsExceeded {
            total_threads: 1152,
            max_threads: 1024,
        };
        chk(Sm90a, 1, 8, 48, 24, 0, too_many);

        let chk_prog = |bx, mr, cons, e| {
            let launch = test_launch(Sm90a, bx, mr);
            let prog = specialized_program(40, cons);
            assert_eq!(
                check_specialized_program_reg_budget(&launch, &prog, 1, 2, 168),
                Err(e)
            );
        };
        chk_prog(384, None, 240, over);
        let bad_blk = BlockShapeMismatch {
            launch_threads: 256,
            split_threads: 384,
        };
        chk_prog(256, None, 232, bad_blk);
        let bad_mr = MaxNRegMismatch {
            launch_maxnreg: 128,
            base_regs: 168,
        };
        chk_prog(384, Some(128), 232, bad_mr);
    }
}
