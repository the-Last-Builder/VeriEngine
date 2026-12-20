//! All 5 adversarial negative-twin classes authored in the production DSL,
//! asserting strictly `0` false `Verdict::Pass` outcomes:
//! 1. Missing barrier wait / wrong phase parity / ring deadlock / wrong `expect_tx`
//! 2. Wrong WGMMA/MMA stride or swizzle / swapped MMA B fragments
//! 3. Off-by-one K-loop trip count / wrong step / skipped last GQA tile / half dot
//! 4. Wrong online-softmax `exp2` rescale / causal mask off-by-one or omitted /
//!    wrong GQA group shift / breached tolerance
//! 5. OOB store / smem slot race / wrong epilogue scale

use verimath::CoreDy;

use super::assert_rejected;
use super::gemm_mma::{MmaFault, MmaGemmCfg, build_mma_gemm};
use super::gemm_wgmma::{WgmmaFault, WgmmaGemmCfg, build_wgmma_gemm};
use super::online_gqa::{MdOnlineGqaCfg, OnlineFault, build_md_online_gqa};

#[test]
fn negative_class1_barriers_parity_deadlock_expect_tx_rejected() {
    for (label, fault) in [
        ("c1_wgmma_missing_wait_full", WgmmaFault::MissingWaitFull),
        ("c1_wgmma_wrong_empty_parity", WgmmaFault::WrongEmptyParity),
        ("c1_wgmma_wrong_full_parity", WgmmaFault::WrongFullParity),
        ("c1_wgmma_wrong_expect_tx", WgmmaFault::WrongExpectTx),
        (
            "c1_wgmma_missing_arrive_empty_deadlock",
            WgmmaFault::MissingArriveEmpty,
        ),
        ("c1_wgmma_bad_init_arrivals", WgmmaFault::BadInitArrivals),
    ] {
        let mut cfg = WgmmaGemmCfg::hopper_baseline();
        cfg.fault = fault;
        let (s, p, l) = build_wgmma_gemm(cfg);
        assert_rejected(label, &s, &p, &l);
    }

    for (label, fault) in [
        ("c1_mma_wrong_empty_parity", MmaFault::WrongEmptyParity),
        (
            "c1_mma_missing_arrive_empty_deadlock",
            MmaFault::MissingArriveEmpty,
        ),
    ] {
        let mut cfg = MmaGemmCfg::blackwell_baseline();
        cfg.fault = fault;
        let (s, p, l) = build_mma_gemm(cfg);
        assert_rejected(label, &s, &p, &l);
    }
}

#[test]
fn negative_class2_swizzle_stride_and_swapped_mma_fragments_rejected() {
    for (label, fault) in [
        ("c2_wgmma_wrong_swizzle_desc", WgmmaFault::WrongSwizzleDesc),
        ("c2_wgmma_wrong_desc_step", WgmmaFault::WrongDescStep),
    ] {
        let mut cfg = WgmmaGemmCfg::hopper_baseline();
        cfg.fault = fault;
        let (s, p, l) = build_wgmma_gemm(cfg);
        assert_rejected(label, &s, &p, &l);
    }

    for (label, fault) in [
        ("c2_mma_wrong_swizzle_addr", MmaFault::WrongSwizzleAddr),
        ("c2_mma_swapped_b_fragments", MmaFault::SwappedBFragments),
    ] {
        let mut cfg = MmaGemmCfg::blackwell_baseline();
        cfg.fault = fault;
        let (s, p, l) = build_mma_gemm(cfg);
        assert_rejected(label, &s, &p, &l);
    }
}

#[test]
fn negative_class3_k_loop_trip_count_step_and_gqa_tile_omission_rejected() {
    for (label, fault) in [
        ("c3_wgmma_off_by_one_k_limit", WgmmaFault::OffByOneKLimit),
        ("c3_wgmma_wrong_k_step", WgmmaFault::WrongKStep),
    ] {
        let mut cfg = WgmmaGemmCfg::hopper_baseline();
        cfg.fault = fault;
        let (s, p, l) = build_wgmma_gemm(cfg);
        assert_rejected(label, &s, &p, &l);
    }

    let mut mma_cfg = MmaGemmCfg::blackwell_baseline();
    mma_cfg.fault = MmaFault::WrongKStep;
    let (s, p, l) = build_mma_gemm(mma_cfg);
    assert_rejected("c3_mma_wrong_k_step", &s, &p, &l);

    for (label, fault) in [
        ("c3_gqa_skip_last_tile", OnlineFault::SkipLastTile),
        ("c3_gqa_omit_half_dot", OnlineFault::OmitHalfDot),
    ] {
        let mut cfg = MdOnlineGqaCfg::sm120a_causal_gqa();
        cfg.fault = fault;
        let (s, p, l) = build_md_online_gqa(cfg);
        assert_rejected(label, &s, &p, &l);
    }
}

#[test]
fn negative_class4_online_softmax_rescale_mask_group_and_tolerance_rejected() {
    for (label, fault) in [
        ("c4_gqa_omit_causal_mask", OnlineFault::OmitMask),
        ("c4_gqa_off_by_one_causal_ge", OnlineFault::OffByOneCausalGe),
        ("c4_gqa_broken_exp2_rescale", OnlineFault::BrokenExp2Rescale),
        ("c4_gqa_wrong_group_shift", OnlineFault::WrongGqaGroupShift),
        ("c4_gqa_breached_tolerance", OnlineFault::TightTolerance),
    ] {
        let mut cfg = MdOnlineGqaCfg::sm120a_causal_gqa();
        cfg.fault = fault;
        let (s, p, l) = build_md_online_gqa(cfg);
        assert_rejected(label, &s, &p, &l);
    }
}

#[test]
fn negative_class5_oob_store_smem_race_and_wrong_epilogue_scale_rejected() {
    for (label, fault) in [
        (
            "c5_wgmma_early_arrive_before_wait_smem_race",
            WgmmaFault::EarlyArriveBeforeWait,
        ),
        ("c5_wgmma_smem_slot_overlap", WgmmaFault::SmemSlotOverlap),
        ("c5_wgmma_oob_store_row", WgmmaFault::OobStoreRow),
    ] {
        let mut cfg = WgmmaGemmCfg::hopper_baseline();
        cfg.fault = fault;
        let (s, p, l) = build_wgmma_gemm(cfg);
        assert_rejected(label, &s, &p, &l);
    }

    let mut wgmma_scale = WgmmaGemmCfg::hopper_baseline();
    wgmma_scale.spec.epilogue_scale = Some(CoreDy { m: 1, e: -2 }); // spec expects 0.25
    wgmma_scale.fault = WgmmaFault::WrongEpilogueScale; // kernel multiplies by 0.5
    let (s, p, l) = build_wgmma_gemm(wgmma_scale);
    assert_rejected("c5_wgmma_wrong_epilogue_scale", &s, &p, &l);

    let mut mma_oob = MmaGemmCfg::blackwell_baseline();
    mma_oob.fault = MmaFault::OobStoreCol;
    let (s, p, l) = build_mma_gemm(mma_oob);
    assert_rejected("c5_mma_oob_store_col", &s, &p, &l);

    let mut mma_scale = MmaGemmCfg::blackwell_baseline();
    mma_scale.spec.epilogue_scale = Some(CoreDy { m: 1, e: -1 }); // spec expects 0.5
    mma_scale.fault = MmaFault::WrongEpilogueScale; // kernel multiplies by 0.25
    let (s, p, l) = build_mma_gemm(mma_scale);
    assert_rejected("c5_mma_wrong_epilogue_scale", &s, &p, &l);
}

#[test]
fn hint_erasure_bit_identical_on_tiled_and_negative_twins() {
    use verikernel::{Hints, RegF32, Represents};
    use verikernel_check::{Verdict, verify};
    use verimath_model::opspec::ValueId;

    let bogus_obs = Represents {
        statement: 0,
        result: RegF32 { id: 0 },
        value: ValueId { node: 0, output: 0 },
        index: 0,
    };
    let oversized_obs = vec![bogus_obs; 4096];
    let contradictory_obs = [
        Represents {
            statement: 1,
            result: RegF32 { id: 0 },
            value: ValueId { node: 0, output: 0 },
            index: 0,
        },
        Represents {
            statement: 1,
            result: RegF32 { id: 0 },
            value: ValueId {
                node: 999,
                output: 0,
            },
            index: 777,
        },
    ];
    fn build_regimes<'a>(
        s: &'a [u8],
        p: &'a [u8],
        l: &'a [u8],
        bogus_obs: &'a Represents,
        oversized_obs: &'a [Represents],
        contradictory_obs: &'a [Represents],
    ) -> Vec<(&'static str, Option<Hints<'a>>)> {
        let foreign_bytes: &'static [u8] = b"foreign-frame-bytes";
        vec![
            ("absent", None),
            (
                "empty",
                Some(Hints {
                    contract: s,
                    program: p,
                    launch: l,
                    observations: &[],
                    scoped: &[],
                    reads_from: &[],
                    tracks: &[],
                }),
            ),
            (
                "matching",
                Some(Hints {
                    contract: s,
                    program: p,
                    launch: l,
                    observations: std::slice::from_ref(bogus_obs),
                    scoped: &[],
                    reads_from: &[],
                    tracks: &[],
                }),
            ),
            (
                "stale_foreign",
                Some(Hints {
                    contract: foreign_bytes,
                    program: foreign_bytes,
                    launch: foreign_bytes,
                    observations: contradictory_obs,
                    scoped: &[],
                    reads_from: &[],
                    tracks: &[],
                }),
            ),
            (
                "oversized",
                Some(Hints {
                    contract: s,
                    program: p,
                    launch: l,
                    observations: oversized_obs,
                    scoped: &[],
                    reads_from: &[],
                    tracks: &[],
                }),
            ),
            (
                "contradictory",
                Some(Hints {
                    contract: s,
                    program: p,
                    launch: l,
                    observations: contradictory_obs,
                    scoped: &[],
                    reads_from: &[],
                    tracks: &[],
                }),
            ),
        ]
    }

    type FrameCase = (&'static str, Vec<u8>, Vec<u8>, Vec<u8>);

    // Passing tiled kernels: every hint regime must Pass with bit-identical PTX bytes.
    let passing_cases: Vec<FrameCase> = vec![
        {
            let (s, p, l) = build_wgmma_gemm(WgmmaGemmCfg::hopper_baseline());
            ("wgmma_sm90a", s, p, l)
        },
        {
            let (s, p, l) = build_mma_gemm(MmaGemmCfg::blackwell_baseline());
            ("mma_sm120a", s, p, l)
        },
        {
            let (s, p, l) = build_md_online_gqa(MdOnlineGqaCfg::sm120a_causal_gqa());
            ("online_gqa_sm120a", s, p, l)
        },
    ];
    for (name, s, p, l) in &passing_cases {
        let mut baseline_ptx: Option<Vec<u8>> = None;
        for (regime, hints) in
            build_regimes(s, p, l, &bogus_obs, &oversized_obs, &contradictory_obs)
        {
            let report = verify(s, p, l, hints.as_ref());
            let Verdict::Pass(checked) = report.verdict else {
                panic!("{name} [{regime}] failed hint erasure: expected Pass");
            };
            let bytes = checked.emit().to_vec();
            if let Some(ref expected) = baseline_ptx {
                assert_eq!(
                    &bytes, expected,
                    "{name} [{regime}] emitted non-identical PTX bytes under hint change"
                );
            } else {
                baseline_ptx = Some(bytes);
            }
        }
    }

    // Negative twins: 0 false Pass under every adversarial hint regime.
    let failing_cases: Vec<FrameCase> = vec![
        {
            let mut cfg = WgmmaGemmCfg::hopper_baseline();
            cfg.fault = WgmmaFault::WrongEmptyParity;
            let (s, p, l) = build_wgmma_gemm(cfg);
            ("neg_wgmma_wrong_parity", s, p, l)
        },
        {
            let mut cfg = MmaGemmCfg::blackwell_baseline();
            cfg.fault = MmaFault::WrongSwizzleAddr;
            let (s, p, l) = build_mma_gemm(cfg);
            ("neg_mma_wrong_swizzle", s, p, l)
        },
        {
            let mut cfg = MdOnlineGqaCfg::sm120a_causal_gqa();
            cfg.fault = OnlineFault::OmitMask;
            let (s, p, l) = build_md_online_gqa(cfg);
            ("neg_online_gqa_omit_mask", s, p, l)
        },
    ];
    for (name, s, p, l) in &failing_cases {
        for (regime, hints) in
            build_regimes(s, p, l, &bogus_obs, &oversized_obs, &contradictory_obs)
        {
            let report = verify(s, p, l, hints.as_ref());
            assert!(
                !matches!(report.verdict, Verdict::Pass(_)),
                "{name} [{regime}] produced false Pass under adversarial hints"
            );
        }
    }
}
