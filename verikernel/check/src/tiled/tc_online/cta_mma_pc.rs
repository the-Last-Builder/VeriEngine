//! Blackwell (`TcBackend::MmaSync`) Stage-1 and Stage-2 closed-form PC layout,
//! instruction classifiers, and dot-step counter transitions.
use super::plan_mma::*;
use super::plan_types::*;
use vstd::prelude::*;

verus! {

/// Whether `pc` lies in Blackwell Stage 1 `[stage1_pc .. after_s1_pc)`.
pub open spec fn mma_in_s1(pcs: TcPcs, pc: nat) -> bool {
    pcs.stage1_pc as nat <= pc && pc < pcs.after_s1_pc as nat
}

/// Whether `pc` lies in Blackwell Stage 2 `[stage2_pc ..= arrive_ce_pc]`.
pub open spec fn mma_in_s2(pcs: TcPcs, pc: nat) -> bool {
    pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat
}

/// Whether `pc` lies in either Blackwell-exclusive loop stage.
pub open spec fn mma_in_range(pcs: TcPcs, pc: nat) -> bool {
    mma_in_s1(pcs, pc) || mma_in_s2(pcs, pc)
}

/// Effective warp-collective iteration counter: flips uniformly across all 32
/// lanes of a warp at the final Stage-2 `MmaSync` (`arrive_ce_pc - 1`).
pub open spec fn mma_effective_iter(pcs: TcPcs, iter: nat, pc: nat) -> nat {
    if pc < pcs.loop_exit_pc as nat && pc >= pcs.arrive_ce_pc as nat {
        iter + 1
    } else {
        iter
    }
}

// ============================================================================
// Stage-1 Closed-Form PC Layout (`[stage1_pc .. after_s1_pc)`)
// ============================================================================
pub open spec fn mma_s1_len(d_halves: int) -> int {
    if d_halves == 1 {
        123int
    } else {
        232int
    }
}

pub open spec fn mma_s1_half_pc(s1_pc: int, dh: int) -> int {
    if dh == 0 {
        s1_pc + 16
    } else {
        s1_pc + 123
    }
}

pub open spec fn mma_s1_ks_base(s1_pc: int, dh: int) -> int {
    if dh == 0 {
        s1_pc + 16
    } else {
        s1_pc + 125
    }
}

pub open spec fn mma_s1_ks_pc(s1_pc: int, dh: int, ks: int) -> int {
    mma_s1_ks_base(s1_pc, dh) + mma_s1_ks_off(ks)
}

pub open spec fn mma_s1_q_swz_pc(s1_pc: int, dh: int, ks: int) -> int {
    let p = mma_s1_ks_pc(s1_pc, dh, ks);
    if ks == 0 {
        p
    } else {
        p + 1
    }
}

pub open spec fn mma_s1_bp0_pc(s1_pc: int, dh: int, ks: int) -> int {
    mma_s1_q_swz_pc(s1_pc, dh, ks) + 7
}

pub open spec fn mma_s1_bp1_pc(s1_pc: int, dh: int, ks: int) -> int {
    mma_s1_bp0_pc(s1_pc, dh, ks) + 9
}

pub open spec fn mma_s1_mma_pc(s1_pc: int, dh: int, ks: int, panel: int) -> int {
    let bp0 = mma_s1_bp0_pc(s1_pc, dh, ks);
    let bp1 = mma_s1_bp1_pc(s1_pc, dh, ks);
    if panel == 0 {
        bp0 + 7
    } else if panel == 1 {
        bp0 + 8
    } else if panel == 2 {
        bp1 + 8
    } else {
        bp1 + 9
    }
}

pub open spec fn mma_s1_ks_of(ks_base: int, pc: int) -> int {
    let d = pc - ks_base;
    if d < 26 {
        0
    } else if d < 53 {
        1
    } else if d < 80 {
        2
    } else {
        3
    }
}

/// Number of completed Stage-1 width-16 dot steps for `s_regs[si]` (`0..=4*d_halves`).
pub open spec fn mma_s1_si_done(s1_pc: int, d_halves: int, pc: int, si: int) -> nat {
    let panel = si / 4;
    if pc < s1_pc + 16 {
        0nat
    } else if d_halves == 1 || pc < s1_pc + 125 {
        if pc >= s1_pc + 123 {
            4nat
        } else {
            let ks = mma_s1_ks_of(s1_pc + 16, pc);
            let mp = mma_s1_mma_pc(s1_pc, 0, ks, panel);
            (if pc > mp {
                ks + 1
            } else {
                ks
            }) as nat
        }
    } else if pc >= s1_pc + 232 {
        8nat
    } else {
        let ks = mma_s1_ks_of(s1_pc + 125, pc);
        let mp = mma_s1_mma_pc(s1_pc, 1, ks, panel);
        (4 + if pc > mp {
            ks + 1
        } else {
            ks
        }) as nat
    }
}

/// Structural classifier for every PC in `[stage1_pc .. after_s1_pc)`.
pub ghost enum MmaS1Kind {
    ZeroS { idx: int },
    AddQh,
    AddKh,
    AddCol { dh: int, ks: int },
    SwzQ { dh: int, ks: int, step: int },
    LdQ { dh: int, ks: int },
    SwzK { dh: int, ks: int, half_k: int, step: int },
    AddKRow { dh: int, ks: int },
    LdK { dh: int, ks: int, half_k: int },
    MmaS1 { dh: int, ks: int, panel: int },
}

pub open spec fn mma_classify_s1(s1_pc: int, d_halves: int, pc: int) -> MmaS1Kind {
    if pc < s1_pc + 16 {
        MmaS1Kind::ZeroS { idx: pc - s1_pc }
    } else if d_halves == 2 && pc == s1_pc + 123 {
        MmaS1Kind::AddQh
    } else if d_halves == 2 && pc == s1_pc + 124 {
        MmaS1Kind::AddKh
    } else {
        let dh = if pc < s1_pc + 123 {
            0
        } else {
            1
        };
        let ks = mma_s1_ks_of(mma_s1_ks_base(s1_pc, dh), pc);
        let p = mma_s1_ks_pc(s1_pc, dh, ks);
        let q_swz = mma_s1_q_swz_pc(s1_pc, dh, ks);
        let bp0 = mma_s1_bp0_pc(s1_pc, dh, ks);
        let bp1 = mma_s1_bp1_pc(s1_pc, dh, ks);
        if ks > 0 && pc == p {
            MmaS1Kind::AddCol { dh, ks }
        } else if pc < q_swz + 6 {
            MmaS1Kind::SwzQ { dh, ks, step: pc - q_swz }
        } else if pc == q_swz + 6 {
            MmaS1Kind::LdQ { dh, ks }
        } else if pc < bp0 + 6 {
            MmaS1Kind::SwzK { dh, ks, half_k: 0, step: pc - bp0 }
        } else if pc == bp0 + 6 {
            MmaS1Kind::LdK { dh, ks, half_k: 0 }
        } else if pc == bp0 + 7 {
            MmaS1Kind::MmaS1 { dh, ks, panel: 0 }
        } else if pc == bp0 + 8 {
            MmaS1Kind::MmaS1 { dh, ks, panel: 1 }
        } else if pc == bp1 {
            MmaS1Kind::AddKRow { dh, ks }
        } else if pc < bp1 + 7 {
            MmaS1Kind::SwzK { dh, ks, half_k: 1, step: pc - (bp1 + 1) }
        } else if pc == bp1 + 7 {
            MmaS1Kind::LdK { dh, ks, half_k: 1 }
        } else if pc == bp1 + 8 {
            MmaS1Kind::MmaS1 { dh, ks, panel: 2 }
        } else {
            MmaS1Kind::MmaS1 { dh, ks, panel: 3 }
        }
    }
}

pub open spec fn mma_s1_is_warp(k: MmaS1Kind) -> bool {
    k is LdQ || k is LdK || k is MmaS1
}

// ============================================================================
// Stage-2 Closed-Form PC Layout (`[stage2_pc ..= arrive_ce_pc]`)
// ============================================================================
pub open spec fn mma_s2_span(d_halves: int) -> int {
    if d_halves == 1 {
        79int
    } else {
        159int
    }
}

pub open spec fn mma_s2_kblk_pc(s2_pc: int, dh: int, k_blk: int) -> int {
    let h = if dh == 0 {
        s2_pc
    } else {
        s2_pc + 80
    };
    if k_blk == 0 {
        h
    } else {
        h + 39
    }
}

pub open spec fn mma_s2_dp_base(s2_pc: int, dh: int, k_blk: int) -> int {
    let p = mma_s2_kblk_pc(s2_pc, dh, k_blk);
    if k_blk == 0 {
        p
    } else {
        p + 1
    }
}

pub open spec fn mma_s2_dp_pc(s2_pc: int, dh: int, k_blk: int, dp: int) -> int {
    mma_s2_dp_base(s2_pc, dh, k_blk) + mma_s2_dp_off(dp)
}

pub open spec fn mma_s2_swz_pc(s2_pc: int, dh: int, k_blk: int, dp: int) -> int {
    let p = mma_s2_dp_pc(s2_pc, dh, k_blk, dp);
    if dp == 0 {
        p
    } else {
        p + 1
    }
}

pub open spec fn mma_s2_mma_pc(s2_pc: int, dh: int, k_blk: int, dp: int, panel: int) -> int {
    mma_s2_swz_pc(s2_pc, dh, k_blk, dp) + 7 + panel
}

pub open spec fn mma_s2_dp_of(dp_base: int, pc: int) -> int {
    let d = pc - dp_base;
    if d < 9 {
        0
    } else if d < 19 {
        1
    } else if d < 29 {
        2
    } else {
        3
    }
}

/// Number of completed Stage-2 width-16 dot steps for `o_regs[oi]` (`0..=2`).
pub open spec fn mma_s2_oi_done(s2_pc: int, pc: int, oi: int) -> nat {
    let dh = oi / 32;
    let dp = (oi % 32) / 8;
    let panel = (oi % 8) / 4;
    if pc > mma_s2_mma_pc(s2_pc, dh, 1, dp, panel) {
        2nat
    } else if pc > mma_s2_mma_pc(s2_pc, dh, 0, dp, panel) {
        1nat
    } else {
        0nat
    }
}

/// Structural classifier for every PC in `[stage2_pc ..= arrive_ce_pc]`.
pub ghost enum MmaS2Kind {
    AddVh,
    AddVRow { dh: int },
    AddVCol { dh: int, k_blk: int, dp: int },
    SwzV { dh: int, k_blk: int, dp: int, step: int },
    LdV { dh: int, k_blk: int, dp: int },
    MmaS2 { dh: int, k_blk: int, dp: int, panel: int },
    ArriveCe,
}

pub open spec fn mma_classify_s2(s2_pc: int, d_halves: int, pc: int) -> MmaS2Kind {
    let arr_pc = s2_pc + mma_s2_span(d_halves);
    if pc == arr_pc {
        MmaS2Kind::ArriveCe
    } else if d_halves == 2 && pc == s2_pc + 79 {
        MmaS2Kind::AddVh
    } else {
        let dh = if pc < s2_pc + 79 {
            0
        } else {
            1
        };
        let h_base = if dh == 0 {
            s2_pc
        } else {
            s2_pc + 80
        };
        let k_blk = if pc < h_base + 39 {
            0
        } else {
            1
        };
        let kblk_pc = mma_s2_kblk_pc(s2_pc, dh, k_blk);
        let dp_base = mma_s2_dp_base(s2_pc, dh, k_blk);
        if k_blk == 1 && pc == kblk_pc {
            MmaS2Kind::AddVRow { dh }
        } else {
            let dp = mma_s2_dp_of(dp_base, pc);
            let p = mma_s2_dp_pc(s2_pc, dh, k_blk, dp);
            let swz = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
            if dp > 0 && pc == p {
                MmaS2Kind::AddVCol { dh, k_blk, dp }
            } else if pc < swz + 6 {
                MmaS2Kind::SwzV { dh, k_blk, dp, step: pc - swz }
            } else if pc == swz + 6 {
                MmaS2Kind::LdV { dh, k_blk, dp }
            } else if pc == swz + 7 {
                MmaS2Kind::MmaS2 { dh, k_blk, dp, panel: 0 }
            } else {
                MmaS2Kind::MmaS2 { dh, k_blk, dp, panel: 1 }
            }
        }
    }
}

pub open spec fn mma_s2_is_warp(k: MmaS2Kind) -> bool {
    k is LdV || k is MmaS2
}

/// Exact single-step transition of `mma_s1_si_done` from `pc` to `pc + 1`.
pub proof fn lemma_mma_s1_done_step(s1_pc: int, d_halves: int, pc: int, si: int)
    requires
        d_halves == 1 || d_halves == 2,
        s1_pc + 16 <= pc < s1_pc + mma_s1_len(d_halves),
        0 <= si < 16,
    ensures
        ({
            let k = mma_classify_s1(s1_pc, d_halves, pc);
            let before = mma_s1_si_done(s1_pc, d_halves, pc, si);
            let after = mma_s1_si_done(s1_pc, d_halves, pc + 1, si);
            match k {
                MmaS1Kind::MmaS1 { dh, ks, panel } if si / 4 == panel => before == (4 * dh
                    + ks) as nat && after == (4 * dh + ks + 1) as nat,
                _ => after == before,
            }
        }),
{
}

/// Exact single-step transition of `mma_s2_oi_done` from `pc` to `pc + 1`.
pub proof fn lemma_mma_s2_done_step(s2_pc: int, d_halves: int, pc: int, oi: int)
    requires
        d_halves == 1 || d_halves == 2,
        s2_pc <= pc < s2_pc + mma_s2_span(d_halves),
        0 <= oi < 32 * d_halves,
    ensures
        ({
            let k = mma_classify_s2(s2_pc, d_halves, pc);
            let before = mma_s2_oi_done(s2_pc, pc, oi);
            let after = mma_s2_oi_done(s2_pc, pc + 1, oi);
            let b0 = oi / 4;
            match k {
                MmaS2Kind::MmaS2 { dh, k_blk, dp, panel } if b0 == dh * 8 + dp * 2 + panel => before
                    == k_blk as nat && after == (k_blk + 1) as nat,
                _ => after == before,
            }
        }),
{
}

} // verus!
