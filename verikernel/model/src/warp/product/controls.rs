//! A preloaded warp, not an execution history. The physical banks match
//! `fragments::sample_r` and `sample_f`, but C swaps both pairs of D ids.
//! The ideal halves and two old C overrides deliberately differ from decoding.
use super::*;
use crate::launch::TargetArch;
use verimath_model::analysis::Cut;

verus! {

spec fn contexts() -> Seq<ThreadContext> {
    Seq::new(
        32,
        |l: int|
            ThreadContext {
                target_arch: TargetArch::Sm120,
                scalar_choices: |_: nat| l,
                coords: ThreadCoords {
                    tid_x: (64 + l) as u32,
                    tid_y: 0,
                    tid_z: 0,
                    lane_id: l as u32,
                    cta_x: 0,
                    cta_y: 0,
                    cta_z: 0,
                    ncta_x: 1,
                    ncta_y: 1,
                    ncta_z: 1,
                },
                params_u32: Map::empty(),
                params_u64: Map::empty(),
            },
    )
}

spec fn inst() -> KernelInst {
    let s = sample_inst(false, false);
    let d = s->MmaSyncBf16M16N8K16_d_f4;
    KernelInst::MmaSyncBf16M16N8K16 {
        d_f4: d,
        a_r4: s->MmaSyncBf16M16N8K16_a_r4,
        b_r2: s->MmaSyncBf16M16N8K16_b_r2,
        c_f4: [d[1], d[0], d[3], d[2]],
    }
}

spec fn lines() -> Seq<FlatPtxLine> {
    seq![FlatPtxLine::Label { id: 0 }, FlatPtxLine::Inst { inst: inst() }, FlatPtxLine::Ret]
}

spec fn warp() -> WarpState {
    let one = Some(0x3f800000int);
    let s = ThreadState {
        pc: 1,
        scalar_ordinal: 7,
        r: seq![Some(0x40003f80int), Some(0x3f803f80int)],
        f: seq![one, one, one, one, Some(0x40000000int)],
        ..spec_initial_state_for_counts(0, 0, 2, 0, 5, Map::empty())
    };
    let v = IdealValues {
        regs: Map::empty().insert(0u32, Cut::point(17real)).insert(1u32, Cut::point(31real)).insert(
            4u32,
            Cut::point(100real),
        ),
        words: Map::empty(),
    };
    WarpState {
        threads: Seq::new(32, |_: int| s),
        ideals: Seq::new(32, |_: int| v),
        traces: Seq::new(32, |_: int| Seq::empty()),
    }
}

spec fn half(l: int, id: u32, h: int) -> real {
    if h == 0 {
        1real
    } else if id == 0 {
        3real
    } else {
        (l + 2) as real
    }
}

spec fn halves() -> Seq<Map<(u32, int), Cut>> {
    Seq::new(
        32,
        |l: int|
            Map::new(
                set![(0u32, 0int), (0u32, 1int), (1u32, 0int), (1u32, 1int)],
                |k: (u32, int)| Cut::point(half(l, k.0, k.1)),
            ),
    )
}

spec fn sample_term(col: int, k: int) -> Number {
    let (la, ia, ha) = a_slot(0, k);
    let (lb, ib, hb) = b_slot(k, col);
    exact(
        half(la, inst()->MmaSyncBf16M16N8K16_a_r4[ia].id, ha) * half(
            lb,
            inst()->MmaSyncBf16M16N8K16_b_r2[ib].id,
            hb,
        ),
    )
}

proof fn sample_dot(col: int)
    requires
        0 <= col < 2,
        ideal_inputs(inst(), warp(), halves()),
    ensures
        ideal_dot(inst(), warp(), halves(), 0, col) == Cut::point(
            (if col == 0 {
                31real
            } else {
                17real
            }) + sum(16, |k: int| sample_term(col, k)).x,
        ),
{
    let f = |k: int| sample_term(col, k);
    let g = |k: int| ideal_product(inst(), halves(), 0, col, k);
    assert forall|k: int| 0 <= k < 16 implies #[trigger] g(k) == Cut::point(f(k).x) by {
        lemma_term(inst(), warp(), halves(), 0, col, k, k);
        let (la, ia, ha) = a_slot(0, k);
        let (lb, ib, hb) = b_slot(k, col);
        verimath_model::analysis::ring::lemma_mul_points(
            half(la, inst()->MmaSyncBf16M16N8K16_a_r4[ia].id, ha),
            half(lb, inst()->MmaSyncBf16M16N8K16_b_r2[ib].id, hb),
        );
    }
    quantity::lemma_sum_points(
        if col == 0 {
            31real
        } else {
            17real
        },
        16,
        f,
        g,
    );
    assert(cd_slot(0, col) == (0, col));
    if col == 0 {
        assert(inst()->MmaSyncBf16M16N8K16_c_f4[0].id == 1);
    } else {
        assert(inst()->MmaSyncBf16M16N8K16_c_f4[1].id == 0);
    }
}

proof fn sample_banks()
    ensures
        r_bank(warp().threads) == sample_r(),
        f_bank(warp().threads) == sample_f(),
{
    assert(r_bank(warp().threads) =~~= sample_r());
    assert(f_bank(warp().threads) =~~= sample_f());
}

proof fn sample_headroom(row: int, col: int)
    requires
        0 <= row < 16,
        0 <= col < 8,
    ensures
        mma_dot(inst(), sample_r(), sample_f(), row, col).has_headroom(TargetArch::Sm120),
{
    hide(Bf16Dot::permits);
    hide(Bf16Dot::has_headroom);
    hide(mma_writes);
    let base = sample_inst(false, false);
    let w = sample_writes(0x41e80000);
    let arch = TargetArch::Sm120;
    lemma_sample_warp();
    lemma_fragment_coverage(row, col, 0);
    lemma_mma_output(arch, base, sample_r(), sample_f(), w, row, col);
    let (l, i) = cd_slot(row, col);
    let dot = mma_dot(base, sample_r(), sample_f(), row, col);
    lemma_dot_error(dot, arch, w[l][i].1);
    // All physical C words are 1. Permuting their ids changes only
    // the ideal reference, never the physical headroom obligation.
    let permuted = mma_dot(inst(), sample_r(), sample_f(), row, col);
    assert(permuted.a =~= dot.a);
    assert(permuted.b =~= dot.b);
    assert(permuted.c == dot.c);
}

proof fn sample_ready()
    ensures
        ready(lines(), contexts(), warp(), halves()),
{
    hide(Bf16Dot::has_headroom);
    hide(mma_dot);
    sample_banks();
    let pre = warp();
    let r = r_bank(pre.threads);
    let f = f_bank(pre.threads);
    assert(participants(contexts()));
    assert(at_mma(lines(), pre.threads));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000)) by (compute_only);
    assert(ideal_inputs(inst(), pre, halves()));
    assert(mma_operands(inst(), r, f));
    assert forall|row: int, col: int| 0 <= row < 16 && 0 <= col < 8 implies (#[trigger] mma_dot(
        inst(),
        r,
        f,
        row,
        col,
    )).has_headroom(contexts()[0].target_arch) by {
        sample_headroom(row, col);
    }
}

proof fn permuted_accumulators() {
    let pre = warp();
    let p = halves();
    sample_ready();
    let post = lemma_progress(lines(), contexts(), pre, p);
    lemma_cell(lines(), contexts(), pre, p, post, p, 0, 0);
    lemma_cell(lines(), contexts(), pre, p, post, p, 0, 1);
    // Four (1 + 9) pairs, then four low ones and four lane-dependent
    // high products. D1 uses old F0 = 17, not newly installed D0 = 129.
    reveal(vstd::arithmetic::power::pow);
    sample_dot(0);
    sample_dot(1);
    assert(31real + sum(16, |k: int| sample_term(0, k)).x == 129real) by (compute);
    assert(17real + sum(16, |k: int| sample_term(1, k)).x == 171real) by (compute);
    verimath_model::analysis::limits::lemma_point_order(171real, 283real);
    assert(post.ideals[0].regs.get(0) == Some(Cut::point(129real)));
    assert(post.ideals[0].regs.get(1) == Some(Cut::point(171real)));
    assert(post.ideals[0].regs.get(1) != Some(Cut::point(283real)));
    lemma_frame(lines(), contexts(), pre, p, post, p, 0);
    assert(post.ideals[0].regs.get(4) == Some(Cut::point(100real)));
    assert(post.threads[0].scalar_ordinal == 7 && post.threads[0].pc == 2);
}

proof fn routing() {
    sample_ready();
    let pre = warp();
    let p = halves();
    let dot = mma_dot(inst(), r_bank(pre.threads), f_bank(pre.threads), 9, 5);
    lemma_term(inst(), pre, p, 9, 5, 2, 3);
    lemma_term(inst(), pre, p, 9, 5, 3, 2);
    lemma_term(inst(), pre, p, 9, 5, 11, 3);
    assert(dot.a[2] == 0x3f80 && dot.b[2] == 0x3f80);
    assert(dot.a[3] == 0x4000 && dot.b[3] == 0x4000);
    assert(dot.a[11] == 0x3f80 && dot.b[11] == 0x3f80);
    verimath_model::analysis::ring::lemma_mul_points(1real, 1real);
    verimath_model::analysis::ring::lemma_mul_points(3real, 3real);
    verimath_model::analysis::ring::lemma_mul_points(7real, 23real);
    assert(ideal_product(inst(), p, 9, 5, 2) == Cut::point(1real));
    assert(ideal_product(inst(), p, 9, 5, 3) == Cut::point(9real));
    assert(a_slot(9, 11) == (5, 3, 1) && b_slot(11, 5) == (21, 1, 1));
    assert(ideal_product(inst(), p, 9, 5, 11) == Cut::point(7real * 23real));
}

proof fn missing_half(post: WarpState) {
    sample_ready();
    let pre = warp();
    let p = halves();
    let missing = p.update(21, p[21].remove((1u32, 1int)));
    assert(!packed_pair(missing[21], inst()->MmaSyncBf16M16N8K16_b_r2[1].id));
    assert(!ideal_inputs(inst(), pre, missing));
    assert(!ready(lines(), contexts(), pre, missing));
    assert(!round(lines(), contexts(), pre, missing, post, missing));
    let bad = contexts().update(21, contexts()[20]);
    assert(!participants(bad)) by {
        assert(bad[21] == contexts()[20]);
    }
    assert(!round(lines(), bad, pre, p, post, p));
}

} // verus!
