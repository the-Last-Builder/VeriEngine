//! Relative rows attempted by one prospective SS or RS issue. The caller
//! binds the four consecutive warps to the same dynamic group. No shared
//! contents, visibility, participation or completion are inferred here.
use super::*;
use crate::model_proofs::warp_descriptor::operands::*;
use address::descriptor;
use banks::Warp;
use fragments::shared::{addresses::*, Key};
use verikernel_model::launch::placement::{descriptor::*, *};
use verikernel_model::warp::descriptor::{operands::*, *};

pub(super) mod coverage;
pub(super) mod projection;
pub(super) mod record;

verus! {

pub(super) struct Rows {
    pub a: Vec<Key>,
    pub b: Vec<Key>,
}

spec fn full(warps: Seq<Warp>) -> bool {
    &&& warps.len() == 4
    &&& forall|i: int| 0 <= i < 4 ==> (#[trigger] warps[i]).lanes@.len() == 32
}

/// Group-local thread order, independent of where this group starts in the CTA.
pub(super) open spec fn placed(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    warps: Seq<Warp>,
    contexts: Seq<ThreadContext>,
    x: Snapshot,
) -> bool {
    &&& contexts.len() == 128 && x.threads.len() == 128
    &&& forall|t: int|
        0 <= t < 128 ==> address::placed(
            s,
            l,
            p,
            &warps[t / 32].lanes@[t % 32].addr,
            contexts[t],
            #[trigger] x.threads[t],
        )
}

spec fn symbol(warps: Seq<Warp>, reg: Reg64, t: int) -> Option<(u32, u64)> {
    descriptor::symbol(&warps[t / 32].lanes@[t % 32].addr, reg)
}

spec fn uniform(warps: Seq<Warp>, reg: Reg64) -> bool {
    &&& symbol(warps, reg, 0) is Some
    &&& forall|t: int| 0 <= t < 128 ==> #[trigger] symbol(warps, reg, t) == symbol(warps, reg, 0)
}

fn check_uniform(warps: &[Warp], reg: Reg64) -> (ok: bool)
    requires
        full(warps@),
    ensures
        ok ==> uniform(warps@, reg),
{
    let Some((region, word)) = descriptor::current(&warps[0].lanes[0].addr, reg) else { return false
    };
    let mut t = 1usize;
    while t < 128
        invariant
            full(warps@),
            1 <= t <= 128,
            forall|i: int| 0 <= i < t ==> #[trigger] symbol(warps@, reg, i) == Some((region, word)),
        decreases 128 - t,
    {
        let lane = &warps[t / 32].lanes[t % 32];
        let Some((r, w)) = descriptor::current(&lane.addr, reg) else { return false };
        if r != region || w != word {
            return false;
        }
        assert(symbol(warps@, reg, t as int) == Some((region, word)));
        t += 1;
    }
    true
}

// Check only one representative k per eight halves. The descriptor's
// row_address depends on k / 8, not k % 8.
spec fn derived(
    l: &CoreLaunch,
    bank: &address::AddrBank,
    reg: Reg64,
    n: int,
    i: int,
    key: Key,
) -> bool {
    forall|s: &OpSpec, p: Placement, ctx: ThreadContext, t: ThreadState| #[trigger]
        address::placed(s, l, p, bank, ctx, t) && admissible(l, p) ==> {
            let w = spec_current_rd(t, reg);
            &&& valid(l, p, key) && w is Ok
            &&& resolve(l, p, w->Ok_0, n, i / 2, 8 * (i % 2)) == Some(base(l, p, key))
        }
}

fn gather(l: &CoreLaunch, bank: &address::AddrBank, reg: Reg64, n: u32) -> (out: Option<Vec<Key>>)
    requires
        spec_wgmma_bf16_width(n as int),
    ensures
        out is Some ==> {
            let keys = out->Some_0@;
            &&& keys.len() == 2 * n
            &&& forall|i: int|
                0 <= i < keys.len() ==> derived(l, bank, reg, n as int, i, #[trigger] keys[i])
        },
{
    hide(resolve);
    hide(admissible);
    hide(address::placed);
    let operand = descriptor::bind(l, bank, reg, n)?;
    let mut keys = Vec::with_capacity(2 * n as usize);
    while keys.len() < 2 * n as usize
        invariant
            spec_wgmma_bf16_width(n as int),
            operand.matches_operand(l, bank, reg, n),
            keys.len() <= 2 * n,
            forall|i: int|
                0 <= i < keys.len() ==> derived(l, bank, reg, n as int, i, #[trigger] keys@[i]),
        decreases 2 * n - keys.len(),
    {
        let i = keys.len() as u32;
        let key = operand.key(i / 2, 8 * (i % 2))?;
        assert(derived(l, bank, reg, n as int, i as int, key));
        keys.push(key);
    }
    Some(keys)
}

proof fn lemma_tile(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    warps: Seq<Warp>,
    contexts: Seq<ThreadContext>,
    x: Snapshot,
    reg: Reg64,
    n: int,
    keys: Seq<Key>,
)
    requires
        full(warps),
        placed(s, l, p, warps, contexts, x),
        admissible(l, p),
        uniform(warps, reg),
        spec_wgmma_bf16_width(n),
        keys.len() == 2 * n,
        forall|i: int|
            0 <= i < keys.len() ==> derived(
                l,
                &warps[0].lanes@[0].addr,
                reg,
                n,
                i,
                #[trigger] keys[i],
            ),
    ensures
        tile(l, p, x, reg, n),
        forall|i: int| 0 <= i < keys.len() ==> valid(l, p, #[trigger] keys[i]),
        forall|line: int, k: int|
            coordinate(n, line, k) ==> #[trigger] half(l, p, x, reg, n, line, k) == base(
                l,
                p,
                keys[2 * line + k / 8],
            ) + 2 * (k % 8),
{
    hide(address::placed);
    hide(admissible);
    let bank = &warps[0].lanes@[0].addr;
    descriptor::lemma_current(s, l, p, bank, contexts[0], x.threads[0], reg);
    assert forall|t: int| 0 <= t < 128 implies #[trigger] spec_current_rd(x.threads[t], reg) == Ok(
        word(x, reg),
    ) by {
        assert(symbol(warps, reg, t) == symbol(warps, reg, 0));
        descriptor::lemma_current(
            s,
            l,
            p,
            &warps[t / 32].lanes@[t % 32].addr,
            contexts[t],
            x.threads[t],
            reg,
        );
    }
    assert forall|line: int, k: int| coordinate(n, line, k) implies #[trigger] resolve(
        l,
        p,
        word(x, reg),
        n,
        line,
        k,
    ) == Some(base(l, p, keys[2 * line + k / 8])) by {
        let i = 2 * line + k / 8;
        assert(i / 2 == line && i % 2 == k / 8);
        assert(derived(l, bank, reg, n, i, keys[i]));
        assert(resolve(l, p, word(x, reg), n, line, 8 * (i % 2)) == Some(base(l, p, keys[i])));
    }
}

impl Rows {
    pub(super) open spec fn exact(
        &self,
        l: &CoreLaunch,
        p: Placement,
        x: Snapshot,
        op: KernelInst,
    ) -> bool {
        &&& addressable(l, p, x, op)
        &&& self.b@.len() == 2 * width(op)
        &&& self.a@.len() == if op is WgmmaMmaAsyncSsBf16 {
            128nat
        } else {
            0nat
        }
        &&& forall|i: int| 0 <= i < self.a@.len() ==> valid(l, p, #[trigger] self.a@[i])
        &&& forall|i: int| 0 <= i < self.b@.len() ==> valid(l, p, #[trigger] self.b@[i])
        &&& forall|row: int, k: int|
            op is WgmmaMmaAsyncSsBf16 && 0 <= row < 64 && 0 <= k < 16 ==> #[trigger] a_key(
                l,
                p,
                x,
                op,
                row,
                k,
            ) == base(l, p, self.a@[2 * row + k / 8]) + 2 * (k % 8)
        &&& forall|col: int, k: int|
            0 <= col < width(op) && 0 <= k < 16 ==> #[trigger] b_key(l, p, x, op, col, k) == base(
                l,
                p,
                self.b@[2 * col + k / 8],
            ) + 2 * (k % 8)
    }

    /// Every attempted half is covered, including absent data. The converse
    /// uses the logical slot, so duplicate keys are allowed.
    pub(super) proof fn lemma_coverage(
        &self,
        l: &CoreLaunch,
        p: Placement,
        x: Snapshot,
        op: KernelInst,
        h: int,
    )
        requires
            self.exact(l, p, x, op),
        ensures
            footprint(l, p, x, op).contains(h) <==> exists|i: int, j: int|
                self.selects(l, p, i, j, h),
    {
        hide(footprint);
        if footprint(l, p, x, op).contains(h) {
            let (r, c, k) = lemma_footprint(l, p, x, op, h);
            if h == b_key(l, p, x, op, c, k) {
                assert(self.selects(l, p, 2 * c + k / 8, k % 8, h));
            } else {
                assert(self.selects(l, p, 2 * r + k / 8, k % 8, h));
            }
        } else if exists|i: int, j: int| self.selects(l, p, i, j, h) {
            let (i, j) = choose|i: int, j: int| self.selects(l, p, i, j, h);
            let k = 8 * (i % 2) + j;
            assert(2 * (i / 2) + k / 8 == i && k % 8 == j);
            if i < self.b@.len() && h == base(l, p, self.b@[i]) + 2 * j {
                lemma_addresses(l, p, x, op, 0, i / 2, k);
            } else {
                lemma_addresses(l, p, x, op, i / 2, 0, k);
            }
        }
    }

    pub(super) open spec fn selects(
        &self,
        l: &CoreLaunch,
        p: Placement,
        i: int,
        j: int,
        h: int,
    ) -> bool {
        &&& 0 <= j < 8
        &&& (0 <= i < self.a@.len() && h == base(l, p, self.a@[i]) + 2 * j) || (0 <= i
            < self.b@.len() && h == base(l, p, self.b@[i]) + 2 * j)
    }
}

pub(super) fn plan(l: &CoreLaunch, warps: &[Warp], op: &KernelInst) -> (out: Option<Rows>)
    ensures
        out is Some ==> {
            &&& warps.len() == 4
            &&& forall|i: int| 0 <= i < 4 ==> (#[trigger] warps@[i]).lanes@.len() == 32
            &&& *op is WgmmaMmaAsyncSsBf16 || *op is WgmmaMmaAsyncRsBf16
            &&& spec_wgmma_bf16_width(width(*op))
            &&& 2 * destinations(*op).len() == width(*op)
            &&& out->Some_0.b@.len() == 2 * width(*op)
            &&& out->Some_0.a@.len() == if *op is WgmmaMmaAsyncSsBf16 {
                128nat
            } else {
                0nat
            }
            &&& forall|s: &OpSpec, p: Placement, contexts: Seq<ThreadContext>, x: Snapshot|
             #[trigger]
                placed(s, l, p, warps@, contexts, x) && admissible(l, p) ==> out->Some_0.exact(
                    l,
                    p,
                    x,
                    *op,
                )
        },
{
    hide(address::placed);
    hide(admissible);
    hide(resolve);
    hide(derived);
    if warps.len() != 4 || !crate::profile::target_supports_wgmma(l.target_arch) {
        return None;
    }
    if warps[0].lanes.len() != 32 || warps[1].lanes.len() != 32 || warps[2].lanes.len() != 32
        || warps[3].lanes.len() != 32 {
        return None;
    }
    let (a_reg, b_reg, n, slots) = match op {
        KernelInst::WgmmaMmaAsyncSsBf16 {
            desc_a,
            desc_b,
            n_dim,
            d_regs,
            trans_a: false,
            trans_b: false,
            ..
        } => (Some(*desc_a), *desc_b, *n_dim, d_regs.len()),
        KernelInst::WgmmaMmaAsyncRsBf16 { desc_b, n_dim, d_regs, trans_b: false, .. } => (
            None,
            *desc_b,
            *n_dim,
            d_regs.len(),
        ),
        _ => return None,
    };
    if !verikernel_format::emit::wgmma_bf16_shape(n, slots) || !check_uniform(warps, b_reg) {
        return None;
    }
    let bank = &warps[0].lanes[0].addr;
    let a = if let Some(reg) = a_reg {
        if !check_uniform(warps, reg) {
            return None;
        }
        gather(l, bank, reg, 64)?
    } else {
        Vec::new()
    };
    let b = gather(l, bank, b_reg, n)?;
    let rows = Rows { a, b };
    proof {
        assert forall|s: &OpSpec, p: Placement, contexts: Seq<ThreadContext>, x: Snapshot|
         #[trigger]
            placed(s, l, p, warps@, contexts, x) && admissible(l, p) implies rows.exact(
            l,
            p,
            x,
            *op,
        ) by {
            lemma_tile(s, l, p, warps@, contexts, x, b_reg, n as int, rows.b@);
            if let Some(reg) = a_reg {
                lemma_tile(s, l, p, warps@, contexts, x, reg, 64, rows.a@);
            }
        }
    }
    Some(rows)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::{CoreSharedDecl, SharedElemKind, TargetArch};

    const A: Reg64 = Reg64 { id: 0 };
    const B: Reg64 = Reg64 { id: 1 };
    const R: Reg32 = Reg32 { id: 0 };
    const DENSE: u64 = 0x0010_0008_0000;

    fn group() -> (CoreLaunch, Vec<Warp>) {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 128;
        l.shared_regions = [91, 7]
            .into_iter()
            .map(|region_id| CoreSharedDecl {
                region_id,
                name: format!("x{region_id}").into_bytes(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 8208,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            })
            .collect();
        l.static_smem_bytes = 16416;
        let mut p = program(vec![KernelInst::SmemBase {
            dst_r: R,
            region_id: 7,
        }]);
        p.reg_f_count = 128;
        p.reg_r_count = 5;
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        let warps = (0..4).map(|i| Warp::new(&k, i).unwrap()).collect();
        (l, warps)
    }

    fn install(l: &CoreLaunch, lane: &mut State, reg: Reg64, region: u32, fields: u64) {
        use KernelInst::*;
        let bank = &mut lane.addr;
        assert!(address::shared::install_base(l, bank, R, region));
        for op in [
            AddU32 {
                dst_r: R,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 16 },
            },
            ShrU32 {
                dst_r: R,
                src_r: R,
                shift: 4,
            },
            AndB32 {
                dst_r: R,
                src_r: R,
                mask: 0x3fff,
            },
            CvtU64U32 {
                dst_rd: reg,
                src_r: R,
            },
            OrB64Imm {
                dst_rd: reg,
                src_rd: reg,
                imm64: fields,
            },
        ] {
            assert!(address::shared::step(l, bank, &op));
        }
    }

    fn fill(l: &CoreLaunch, warps: &mut [Warp], reg: Reg64, region: u32, fields: u64) {
        for warp in warps {
            for lane in &mut warp.lanes {
                install(l, lane, reg, region, fields);
            }
        }
    }

    fn op(n_dim: u32, ss: bool) -> KernelInst {
        let d_regs = (0..n_dim / 2)
            .map(|id| RegF32 { id })
            .collect::<Vec<_>>()
            .into();
        if ss {
            KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a: A,
                desc_b: B,
                n_dim,
                scale_d: false,
                trans_a: false,
                trans_b: false,
            }
        } else {
            KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs,
                a_r4: [R; 4],
                desc_b: B,
                n_dim,
                scale_d: false,
                trans_b: false,
            }
        }
    }

    #[test]
    fn every_width_including_upper_planes_and_permuted_origins() {
        let (l, mut warps) = group();
        fill(&l, &mut warps, A, 91, DENSE);
        fill(&l, &mut warps, B, 7, DENSE);
        for n in (8..=256).step_by(8) {
            let rows = plan(&l, &warps, &op(n, true)).unwrap();
            assert_eq!(rows.a.len(), 128);
            assert_eq!(rows.b.len(), 2 * n as usize);
            // Decode actual words independently at two different orders and origins.
            for (a, b) in [(0, 8208), (24592, 16384)] {
                for (keys, id, start, lines) in [(&rows.a, 91, a, 64), (&rows.b, 7, b, n)] {
                    let word = DENSE | u64::from(start / 16 + 1u32);
                    for line in 0..lines {
                        for k in [0, 7, 8, 15] {
                            let absolute =
                                descriptor::row(word, start, 8208, lines, line, k).unwrap();
                            assert_eq!(keys[(2 * line + k / 8) as usize], (id, absolute - start));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn full_width_uses_the_last_declarations_actual_extent() {
        let (mut l, mut warps) = group();
        let last = l.shared_regions.pop().unwrap();
        for region_id in 100..2598 {
            l.shared_regions.push(CoreSharedDecl {
                region_id,
                name: format!("x{region_id}").into_bytes(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 16,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            });
        }
        l.shared_regions.push(last);
        l.static_smem_bytes += 2498 * 16;
        l.max_smem_limit = l.static_smem_bytes;
        fill(&l, &mut warps, B, 7, DENSE);
        let rs = op(256, false);
        let rows = plan(&l, &warps, &rs).unwrap();
        assert_eq!(rows.b[511], (7, 8192));

        // The first declaration still has space, but cannot supply the last row.
        l.shared_regions.last_mut().unwrap().count -= 1;
        assert!(plan(&l, &warps, &rs).is_none());
        l.shared_regions.pop();
        assert!(plan(&l, &warps, &rs).is_none());
        fill(&l, &mut warps, B, 91, DENSE);
        assert_eq!(plan(&l, &warps, &rs).unwrap().b[511], (91, 8192));
    }

    #[test]
    fn current_symbol_and_full_word_must_agree_even_on_the_last_lane() {
        let (l, mut warps) = group();
        fill(&l, &mut warps, A, 91, DENSE);
        fill(&l, &mut warps, B, 7, DENSE);
        let ss = op(24, true);
        // Same first row and legal but different leading offsets.
        install(&l, &mut warps[3].lanes[31], A, 91, 0x0010_0009_0000);
        assert!(plan(&l, &warps, &ss).is_none());
        install(&l, &mut warps[3].lanes[31], A, 91, DENSE);
        install(&l, &mut warps[2].lanes[0], B, 91, DENSE);
        assert!(plan(&l, &warps, &ss).is_none());
        install(&l, &mut warps[2].lanes[0], B, 7, DENSE);
        assert!(plan(&l, &warps, &ss).is_some());
        assert!(plan(&l, &warps[..3], &ss).is_none());
        warps[1].lanes.pop();
        assert!(plan(&l, &warps, &ss).is_none());
    }

    #[test]
    fn rs_omits_a_but_checks_fields_and_last_row() {
        let (mut l, mut warps) = group();
        let rs = op(256, false);
        for fields in [DENSE | (1 << 63), 8 << 16, 16 << 32] {
            fill(&l, &mut warps, B, 7, fields);
            assert!(plan(&l, &warps, &rs).is_none());
        }
        fill(&l, &mut warps, B, 7, DENSE);
        assert!(plan(&l, &warps, &op(256, true)).is_none());
        let rows = plan(&l, &warps, &rs).unwrap();
        assert!(rows.a.is_empty());
        assert_eq!(rows.b[511], (7, 8192));
        for n in [0, 7, 9, 264] {
            assert!(plan(&l, &warps, &op(n, false)).is_none());
        }
        l.shared_regions[1].count -= 1;
        assert!(plan(&l, &warps, &rs).is_none());
    }

    #[test]
    fn joint_ss_and_packed_rs_share_an_image_and_carry_all_accumulators() {
        use crate::scalar::float::immediate;
        use verimath_check::numerics::affine;
        let (l, mut warps) = group();
        let mut p = program(vec![]);
        p.reg_f_count = 128;
        p.reg_r_count = 5;
        for reg in [A, B] {
            fill(&l, &mut warps, reg, 7, DENSE);
        }
        let mut shared = fragments::shared::Shared::empty();
        let one = immediate(1.0_f32.to_bits()).unwrap();
        let two = immediate(2.0_f32.to_bits()).unwrap();
        let rows =
            |start: u32| std::array::from_fn::<_, 32, _>(|i| (7, 16 * (1 + start + i as u32)));
        for offset in [0, 32, 64, 96] {
            assert!(shared.store(&rows(offset), &[[one; 8]; 32], 0));
        }
        // One common image, two logical operands. A same-generation read
        // cannot succeed even though every attempted byte was just written.
        let ss = op(16, true);
        assert!(matches!(
            group_issue::advance(&p, &l, 0, &ss, &mut warps, &mut shared, 0),
            Err(Stop::Memory { pc: 0 })
        ));
        let r = group_issue::advance(&p, &l, 0, &ss, &mut warps, &mut shared, 1).unwrap();
        assert_eq!(r.b, r.a[..32]);
        for w in &mut warps {
            for bank in &mut w.pairs {
                bank[1..5].fill(Some([two, two]));
            }
        }
        let rs = KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs: (0..8)
                .rev()
                .map(|id| RegF32 { id })
                .collect::<Vec<_>>()
                .into(),
            a_r4: [1, 2, 3, 4].map(|id| Reg32 { id }),
            desc_b: B,
            n_dim: 16,
            scale_d: true,
            trans_b: false,
        };
        let keys = group_issue::advance(&p, &l, 0, &rs, &mut warps, &mut shared, 1).unwrap();
        assert!(keys.a.is_empty());
        assert_eq!(keys.b, r.b);
        let expected = immediate(48.0_f32.to_bits()).unwrap();
        for w in &warps {
            assert_eq!((w.pc, w.steps), (2, 2));
            for lane in &w.lanes {
                for v in &lane.bank[..8] {
                    assert!(affine::equivalent(v.unwrap().ideal, expected.ideal));
                }
                assert!(lane.bank[8].is_none());
            }
        }
        assert!(!shared.store(&rows(0), &[[two; 8]; 32], 1));
        warps[3].pairs[31][4] = None;
        assert!(matches!(
            group_issue::advance(&p, &l, 0, &rs, &mut warps, &mut shared, 1),
            Err(Stop::Float { pc: 2 })
        ));
        assert!(warps.iter().all(|w| (w.pc, w.steps) == (2, 2)));
    }

    #[test]
    fn overlapping_reads_retain_each_logical_slot() {
        let (l, mut warps) = group();
        // The second K plane of line zero is also the first plane of line eight.
        for reg in [A, B] {
            fill(&l, &mut warps, reg, 7, 0x0008_0008_0000);
        }
        let rows = plan(&l, &warps, &op(24, true)).unwrap();
        assert_eq!(rows.a[1], (7, 144));
        assert_eq!(rows.a[16], rows.a[1]);
        assert_eq!(rows.b, rows.a[..48]);
    }
}
