//! One proxy fence or aligned warpgroup fetch, not a scheduling policy. A
//! failed value transfer can have touched the CTA; stop rather than retry.
use super::{
    banks::Warp,
    fragments::shared::{events, Key, Line, Shared},
    operand_rows::Rows,
    witness::*,
    *,
};
use crate::profile::target_supports_wgmma;
use crate::scalar::tensor::warpgroup as decode;
use verikernel_model::launch::{placement, TargetArch};
use verikernel_model::satisfaction::{
    grid::cta,
    grouped::{
        barrier::{self, warpgroup},
        realization::{dispatch, packet as physical, Live},
    },
};
use verikernel_model::warp::{self, descriptor::issue, retirement as ordering};
use verimath_check::graph::formula::*;

pub(super) mod serve;

verus! {

// Both dispatch cases consume one actual contiguous warp window and
// replace exactly that interval in the same CTA.
pub(super) open spec fn block_geometry(l: &CoreLaunch, c: int) -> bool {
    grid_geometry(l) && l.block[0] % 32 == 0 && 0 <= c < grid_ctas(l)
}

pub(super) open spec fn window(ws: Seq<Warp>, g: int, count: int) -> Seq<Warp> {
    ws.subrange(g, g + count)
}

pub(super) open spec fn replaced(ws: Seq<Warp>, g: int, dst: Seq<Warp>) -> Seq<Warp> {
    ws.take(g) + dst + ws.skip(g + dst.len())
}

pub(super) open spec fn fetched(
    l: &CoreLaunch,
    m: &VerifiedPtxModule,
    g: int,
    src: &[Warp],
) -> bool {
    let pc = src[0].pc;
    let line = m.lines@[pc as int];
    let op = line->Inst_inst;
    &&& 0 <= g && g + src.len() <= cta::warps(l)
    &&& m.target_arch == l.target_arch
    &&& pc < m.lines.len() && line is Inst
    &&& if op is FenceProxyAsyncSharedCta {
        src.len() == 1
    } else {
        &&& src.len() == 4 && warpgroup::leader(g) == g
        &&& warpgroup::collective(op) && l.target_arch.spec_supports_wgmma()
    }
    &&& forall|j: int| 0 <= j < src.len() ==> (#[trigger] src[j]).pc == pc
}

pub(super) open spec fn transfer(
    p: &KernelProgram,
    l: &CoreLaunch,
    m: &VerifiedPtxModule,
    g: int,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    epoch: usize,
    rows: Option<Rows>,
) -> bool {
    let op = m.lines@[src[0].pc as int]->Inst_inst;
    &&& fetched(l, m, g, src)
    &&& dst.len() == src.len()
    &&& forall|j: int|
        0 <= j < dst.len() ==> {
            let d = #[trigger] dst[j];
            &&& d.coords == src[j].coords && d.lanes@.len() == 32 && d.pairs@.len() == 32
            &&& d.pc == src[j].pc + 1 && d.steps == src[j].steps + 1
        }
    &&& ordering::valid_wait(op)
    &&& rows is Some <==> ordering::issue(op)
    &&& match rows {
        Some(r) => {
            &&& decode::valid(p, l, (g / 4) as u32, &op)
            &&& group_issue::transfer(l, op, src, dst, before, after, epoch, &r)
        },
        None => before == after && packet_controls::transfer(src, dst, op),
    }
}

/// Borrow the actual lowering. The physical warp ordinal is not a group
/// number, even when the window is just one warp.
fn step(
    p: &KernelProgram,
    l: &CoreLaunch,
    m: &VerifiedPtxModule,
    g: usize,
    ws: &mut [Warp],
    shared: &mut Shared,
    epoch: usize,
) -> (out: Result<Option<Rows>, Stop>)
    requires
        old(shared).valid(),
    ensures
        final(shared).valid(),
        out is Ok ==> transfer(
            p,
            l,
            m,
            g as int,
            old(ws),
            final(ws)@,
            old(shared).view(),
            final(shared).view(),
            epoch,
            out->Ok_0,
        ),
{
    hide(decode::valid);
    if ws.is_empty() {
        return Err(Stop::Control { pc: 0 });
    }
    let pc = ws[0].pc;
    if pc >= m.lines.len() {
        return Err(Stop::MissingReturn);
    }
    let FlatPtxLine::Inst { inst } = &m.lines[pc] else {
        return Err(Stop::Unsupported { pc });
    };
    match (m.target_arch, l.target_arch) {
        (TargetArch::Sm90, TargetArch::Sm90)
        | (TargetArch::Sm90a, TargetArch::Sm90a)
        | (TargetArch::Sm120, TargetArch::Sm120)
        | (TargetArch::Sm120a, TargetArch::Sm120a) => {},
        _ => return Err(Stop::Unsupported { pc }),
    }
    let Some(joint) = control::classify(inst) else {
        return Err(Stop::Unsupported { pc });
    };
    if joint && !target_supports_wgmma(l.target_arch) {
        return Err(Stop::Unsupported { pc });
    }
    let n = if joint {
        4usize
    } else {
        1usize
    };
    if ws.len() != n || (joint && g % 4 != 0) || l.block[1] != 1 || l.block[2] != 1 || l.block[0]
        > 1024 || l.block[0] % 32 != 0 || g > 32 || g + n > (l.block[0] / 32) as usize {
        return Err(Stop::Control { pc });
    }
    let mut j = 0usize;
    while j < n
        invariant
            j <= n == ws.len() <= 4,
            g <= 32,
            ws@ == old(ws)@,
            shared.valid(),
            forall|i: int| 0 <= i < j ==> (#[trigger] ws[i]).pc == pc,
        decreases n - j,
    {
        let a = &ws[j];
        if a.pc != pc || a.coords[0].tid_x != (32 * (g + j)) as u32 || a.coords[0].cta_x
            != ws[0].coords[0].cta_x || a.lanes.len() != 32 || a.pairs.len() != 32 {
            return Err(Stop::Control { pc });
        }
        if a.steps == usize::MAX {
            return Err(Stop::Budget { pc, steps: a.steps });
        }
        j += 1;
    }
    assert(fetched(l, m, g as int, old(ws)));
    if matches!(inst, KernelInst::WgmmaMmaAsyncSsBf16 { .. } | KernelInst::WgmmaMmaAsyncRsBf16 { .. }) {
        let rows = group_issue::advance(p, l, (g / 4) as u32, inst, ws, shared, epoch)?;
        Ok(Some(rows))
    } else {
        if !packet_controls::advance(ws, inst) {
            return Err(Stop::Control { pc });
        }
        Ok(None)
    }
}

pub(super) fn advance(
    k: &Prepared,
    g: usize,
    ws: &mut [Warp],
    shared: &mut Shared,
    epoch: usize,
) -> (out: Result<Option<Rows>, Stop>)
    requires
        old(shared).valid(),
    ensures
        final(shared).valid(),
        out is Ok ==> transfer(
            &k.program,
            &k.launch,
            &k.module,
            g as int,
            old(ws),
            final(ws)@,
            old(shared).view(),
            final(shared).view(),
            epoch,
            out->Ok_0,
        ),
{
    step(&k.program, &k.launch, &k.module, g, ws, shared, epoch)
}

/// The same PC establishes a common fetch, not eligibility. Every member
/// also needs its own released history and well-formed lane projection.
proof fn lemma_ready(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    src: &[Warp],
    z: Live,
    g: int,
    head: int,
    epoch: usize,
    end: Option<Option<nat>>,
)
    requires
        block_geometry(&k.launch, c),
        k.module.lines@ == kernel_lines(&k.program),
        x.valid(k),
        projected(k, c, x, ws, z),
        service::fresh(z),
        epochs::frontier(x.block(k, c), z.xs, epoch as nat, head, end),
        0 <= head <= g && g + src.len() <= ws.len() == cta::warps(&k.launch),
        src@ == window(ws, g, src.len() as int),
        fetched(&k.launch, &k.module, g, src),
    ensures
        ({
            let b = x.block(k, c);
            let op = physical::fetched(b, z.xs[g]);
            &&& z.xs.len() == ws.len()
            &&& ws[g] == src[0]
            &&& k.module.lines@[src[0].pc as int] == (FlatPtxLine::Inst { inst: op })
            &&& src.len() == 1 || (src.len() == 4 && warpgroup::leader(g) == g)
            &&& ordering::issue(op) ==> src.len() == 4
            &&& z.xs[g].visits.len() == epoch
            &&& warpgroup::ready(b, z.xs, g)
            &&& physical::handles(b, g, z.xs[g]) && physical::bound(&k.launch, x.place, b, z, g)
            &&& warpgroup::width(b, z.xs, g) == src.len()
            &&& warpgroup::site(z.xs[g]) == (epoch as nat, src[0].pc as nat)
            &&& physical::fetched(b, z.xs[g]) == k.module.lines@[src[0].pc as int]->Inst_inst
            &&& z.xs[g].group.round == src[0].steps
            &&& !z.seen.dom().contains((g, z.xs[g].group.round))
        }),
{
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    hide(cells::binding);
    hide(placement::admissible);
    hide(barrier::fixed);
    hide(barrier::released);
    hide(spec_state_well_formed);
    hide(address::placed);
    hide(State::represents);
    hide(fragments::values::represents);
    hide(work_instruction);
    let l = &k.launch;
    let b = x.block(k, c);
    crate::model_proofs::satisfaction_grid::cta::lemma_launch(
        l,
        &k.program,
        x.base,
        x.choices,
        x.mem,
        c,
    );
    let pc = src[0].pc;
    let op = k.module.lines@[pc as int]->Inst_inst;
    assert(src[0] == ws[g]);
    assert forall|h: int| g <= h < g + src.len() implies {
        let a = #[trigger] z.xs[h];
        &&& barrier::eligible(b, z.xs, h) && barrier::at_work(b, h, a)
        &&& warpgroup::site(a) == (epoch as nat, pc as nat)
        &&& physical::fetched(b, a) == op
    } by {
        epochs::lemma_peer(b, z.xs, epoch as nat, head, end, h);
        assert(ws[h] == src[h - g]);
        assert(ws[h].pc == pc);
        let w = z.xs[h].group.warp;
        assert(w.threads[0].pc == pc);
        assert(warp::warp_ready(b.lines, w.threads));
    }
    assert(barrier::at_work(b, g, z.xs[g]));
    assert(warpgroup::ready(b, z.xs, g));
}

// Splicing the updated window depends on coordinates and counters only.
// Keep subrange indexing independent of descriptor and history evaluation.
proof fn lemma_splice(
    l: &CoreLaunch,
    c: int,
    g: int,
    ws: Seq<Warp>,
    src: &[Warp],
    dst: Seq<Warp>,
    z: Live,
    y: Live,
)
    requires
        0 <= g && g + src.len() <= ws.len(),
        src@ == window(ws, g, src.len() as int),
        dst.len() == src.len(),
        forall|h: int| #![trigger ws[h]] 0 <= h < ws.len() ==> positioned(l, c, h, &ws[h]),
        forall|h: int|
            0 <= h < ws.len() && !(g <= h < g + dst.len()) ==> #[trigger] y.xs[h] == z.xs[h],
        forall|j: int|
            0 <= j < dst.len() ==> {
                let d = #[trigger] dst[j];
                &&& d.coords == src[j].coords && d.lanes@.len() == 32 && d.pairs@.len() == 32
                &&& d.pc == src[j].pc + 1 && d.steps == src[j].steps + 1
            },
    ensures
        ({
            let next = replaced(ws, g, dst);
            forall|h: int|
                0 <= h < ws.len() ==> {
                    let d = #[trigger] next[h];
                    &&& positioned(l, c, h, &d)
                    &&& d.coords == ws[h].coords
                    &&& if g <= h < g + dst.len() {
                        d.steps == ws[h].steps + 1 && d.pc == ws[h].pc + 1
                    } else {
                        d == ws[h] && y.xs[h] == z.xs[h]
                    }
                }
        }),
{
    let next = replaced(ws, g, dst);
    assert forall|h: int| 0 <= h < ws.len() implies {
        let d = #[trigger] next[h];
        &&& positioned(l, c, h, &d)
        &&& d.coords == ws[h].coords
        &&& if g <= h < g + dst.len() {
            d.steps == ws[h].steps + 1 && d.pc == ws[h].pc + 1
        } else {
            d == ws[h] && y.xs[h] == z.xs[h]
        }
    } by {
        if g <= h < g + dst.len() {
            assert(next[h] == dst[h - g]);
            assert(src[h - g] == ws[h]);
        } else {
            assert(next[h] == ws[h]);
        }
    }
}

pub(super) proof fn lemma_step(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    z: Live,
    g: int,
    head: int,
    epoch: usize,
    end: Option<Option<nat>>,
    rows: Option<Rows>,
) -> (y: Live)
    requires
        block_geometry(&k.launch, c),
        k.module.lines@ == kernel_lines(&k.program),
        0 <= head <= g && g + src.len() <= ws.len() == cta::warps(&k.launch),
        forall|h: int| #![trigger ws[h]] 0 <= h < ws.len() ==> positioned(&k.launch, c, h, &ws[h]),
        x.valid(k),
        projected(k, c, x, ws, z),
        service::fresh(z),
        events::represents(&k.launch, x.place, before, z.seen, epoch, old_at(&k.contract, &x.inp)),
        epochs::frontier(x.block(k, c), z.xs, epoch as nat, head, end),
        src@ == window(ws, g, src.len() as int),
        transfer(&k.program, &k.launch, &k.module, g, src, dst, before, after, epoch, rows),
    ensures
        dispatch::apply(&k.launch, x.place, x.block(k, c), x.requests, z, g) == Some(y),
        service::fresh(y),
        projected(k, c, x, replaced(ws, g, dst), y),
        events::represents(&k.launch, x.place, after, y.seen, epoch, old_at(&k.contract, &x.inp)),
        epochs::frontier(x.block(k, c), y.xs, epoch as nat, head, end),
        y.xs.len() == z.xs.len() && y.views == z.views,
        ({
            let b = x.block(k, c);
            let op = physical::fetched(b, z.xs[g]);
            let id = (g, z.xs[g].group.round);
            &&& warpgroup::ready(b, z.xs, g) && physical::handles(b, g, z.xs[g])
            &&& physical::bound(&k.launch, x.place, b, z, g)
            &&& warpgroup::width(b, z.xs, g) == src.len() == dst.len()
            &&& dst.len() == 1 || (dst.len() == 4 && warpgroup::leader(g) == g)
            &&& warpgroup::site(z.xs[g]) == (epoch as nat, ws[g].pc as nat)
            &&& k.module.lines@[ws[g].pc as int] == (FlatPtxLine::Inst { inst: op })
            &&& id == (g, ws[g].steps as nat) && !z.seen.dom().contains(id)
            &&& rows is Some <==> ordering::issue(op)
            &&& match rows {
                Some(r) => {
                    &&& r.exact(&k.launch, x.place, issue::snapshot(physical::image(z, g)), op)
                    &&& y.seen == z.seen.insert(id, physical::access(&k.launch, x.place, z, g, op))
                },
                None => y.seen == z.seen && after == before,
            }
        }),
        ({
            let next = replaced(ws, g, dst);
            forall|h: int|
                0 <= h < ws.len() ==> {
                    let d = #[trigger] next[h];
                    &&& positioned(&k.launch, c, h, &d)
                    &&& d.coords == ws[h].coords
                    &&& if g <= h < g + dst.len() {
                        d.steps == ws[h].steps + 1 && d.pc == ws[h].pc + 1
                    } else {
                        d == ws[h] && y.xs[h] == z.xs[h]
                    }
                }
        }),
{
    // Project the selected dispatch with its normal definitions. Selective
    // hiding here makes resolution of unrelated definitions a search at
    // every branch; the splice lemma already isolates sequence reasoning.
    let b = x.block(k, c);
    lemma_ready(k, c, x, ws, src, z, g, head, epoch, end);
    let op = physical::fetched(b, z.xs[g]);
    let y = match rows {
        Some(r) => {
            assert(ordering::issue(op));
            assert(src.len() == 4 && dst.len() == 4);
            assert(src@ == window(ws, g, 4));
            assert forall|j: int| 0 <= j < 4 implies (#[trigger] dst[j]).steps == src[j].steps + 1
                && dst[j].pc == src[j].pc + 1 by {};
            packet_values::lemma_step(k, c, x, ws, z, g, op, src, dst, before, after, epoch, &r)
        },
        None => packet_controls::lemma_step(k, c, x, ws, z, g, src, dst, op),
    };
    epochs::lemma_preserved(b, z.xs, epoch as nat, head, end, y.xs);
    lemma_splice(&k.launch, c, g, ws, src, dst, z, y);
    y
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::operands::validate_program_regs_and_arch;
    use crate::scalar::{
        float::immediate,
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        emit::lower_ptx, launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::{CoreSharedDecl, SharedElemKind};
    use verimath_check::numerics::affine;
    use KernelInst::*;

    const R: Reg32 = Reg32 { id: 0 };
    const D: Reg64 = Reg64 { id: 0 };

    // Prepare only the supported bank allocation. The packet programs go
    // through real operand validation and lowering, not scalar admission.
    fn banks(arch: TargetArch) -> (Prepared, Vec<Warp>, Shared) {
        let (s, mut l) = inputs(arch);
        l.block[0] = 256;
        l.static_smem_bytes = 2048;
        l.shared_regions.push(CoreSharedDecl {
            region_id: 7,
            name: b"tile".to_vec(),
            align_bytes: 16,
            elem_bytes: 1,
            count: 2048,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        });
        let mut p = program(vec![SmemBase {
            dst_r: R,
            region_id: 7,
        }]);
        p.reg_f_count = 4;
        p.reg_r_count = 2;
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        let (ws, shared) = witness::begin(&k, 0).unwrap();
        (k, ws, shared)
    }

    fn lower(l: &CoreLaunch, ops: Vec<KernelInst>) -> (KernelProgram, VerifiedPtxModule) {
        let mut p = program(ops);
        p.reg_f_count = 4;
        p.reg_r_count = 2;
        validate_program_regs_and_arch(&p, l).unwrap();
        let m = lower_ptx(l, &p).unwrap();
        (p, m)
    }

    #[test]
    fn proxy_and_collectives_follow_the_actual_nonzero_window() {
        let (k, mut ws, mut shared) = banks(TargetArch::Sm90a);
        let l = &k.launch;
        let (p, m) = lower(
            l,
            vec![
                FenceProxyAsyncSharedCta,
                WgmmaFence,
                WgmmaCommitGroup,
                WgmmaWaitGroup { max_pending: 7 },
            ],
        );
        ws[6].steps = 13;
        for g in [6, 5, 7, 4] {
            assert!(step(&p, l, &m, g, &mut ws[g..=g], &mut shared, 0)
                .unwrap()
                .is_none());
        }
        for _ in 0..3 {
            assert!(step(&p, l, &m, 4, &mut ws[4..], &mut shared, 0)
                .unwrap()
                .is_none());
        }
        for (g, w) in ws.iter().enumerate() {
            let pc = if g < 4 { 0 } else { 4 };
            assert_eq!((w.pc, w.steps), (pc, pc + if g == 6 { 13 } else { 0 }));
        }
        assert!(matches!(
            step(&p, l, &m, 4, &mut ws[4..], &mut shared, 0),
            Err(Stop::Unsupported { pc: 4 })
        ));
    }

    #[test]
    fn malformed_windows_stop_before_any_member_moves() {
        let (k, mut ws, mut shared) = banks(TargetArch::Sm90a);
        assert!(matches!(
            advance(&k, 4, &mut ws[4..], &mut shared, 0),
            Err(Stop::Unsupported { pc: 0 })
        ));
        let l = &k.launch;
        let (p, m) = lower(l, vec![WgmmaFence, WgmmaFence]);
        let mut run = |g, w: &mut [Warp]| step(&p, l, &m, g, w, &mut shared, 0);
        for (g, start, end) in [
            (1, 1, 5),
            (0, 4, 8),
            (4, 4, 7),
            (8, 8, 8),
            (usize::MAX, 4, 8),
        ] {
            assert!(matches!(
                run(g, &mut ws[start..end]),
                Err(Stop::Control { .. })
            ));
        }
        ws[7].pc = 1;
        assert!(matches!(run(4, &mut ws[4..]), Err(Stop::Control { .. })));
        ws[7].pc = 0;
        ws[7].steps = usize::MAX;
        assert!(matches!(run(4, &mut ws[4..]), Err(Stop::Budget { .. })));
        ws[7].steps = 0;
        ws[4].pc = usize::MAX;
        assert!(matches!(run(4, &mut ws[4..]), Err(Stop::MissingReturn)));
        ws[4].pc = 0;
        ws[7].pairs.pop();
        assert!(matches!(run(4, &mut ws[4..]), Err(Stop::Control { .. })));
        assert!(ws.iter().all(|w| w.steps == 0 && w.pc == 0));
    }

    #[test]
    fn proxy_needs_one_warp_but_not_wgmma_support() {
        let (k, mut ws, mut shared) = banks(TargetArch::Sm120a);
        let l = &k.launch;
        let (p, m) = lower(l, vec![FenceProxyAsyncSharedCta]);
        assert!(step(&p, l, &m, 0, &mut ws[..4], &mut shared, 0).is_err());
        assert!(step(&p, l, &m, 3, &mut ws[3..4], &mut shared, 0)
            .unwrap()
            .is_none());
        assert_eq!((ws[3].pc, ws[3].steps), (1, 1));
        let p = program(vec![WgmmaFence]);
        assert!(validate_program_regs_and_arch(&p, l).is_err());
        let m = lower_ptx(l, &p).unwrap();
        assert!(matches!(
            step(&p, l, &m, 4, &mut ws[4..], &mut shared, 0),
            Err(Stop::Unsupported { pc: 0 })
        ));
    }

    #[test]
    fn invalid_wait_is_not_a_control_step() {
        let (k, mut ws, mut shared) = banks(TargetArch::Sm90a);
        let l = &k.launch;
        let p = program(vec![WgmmaWaitGroup { max_pending: 8 }]);
        assert!(validate_program_regs_and_arch(&p, l).is_err());
        let m = lower_ptx(l, &p).unwrap();
        assert!(step(&p, l, &m, 4, &mut ws[4..], &mut shared, 0).is_err());
        assert!(ws.iter().all(|w| w.pc == 0 && w.steps == 0));
    }

    #[test]
    fn issue_checks_the_last_counter_before_reading_unset_descriptors() {
        let (k, mut ws, mut shared) = banks(TargetArch::Sm90a);
        let l = &k.launch;
        let (p, m) = lower(
            l,
            vec![WgmmaMmaAsyncSsBf16 {
                d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
                desc_a: D,
                desc_b: D,
                n_dim: 8,
                scale_d: false,
                trans_a: false,
                trans_b: false,
            }],
        );
        ws[7].steps = usize::MAX;
        assert!(matches!(
            step(&p, l, &m, 4, &mut ws[4..], &mut shared, 0),
            Err(Stop::Budget { pc: 0, .. })
        ));
        assert!(matches!(
            step(&p, l, &m, 0, &mut ws[..4], &mut shared, 0),
            Err(Stop::Memory { pc: 0 })
        ));
        assert!(ws.iter().all(|w| w.pc == 0));
    }

    #[test]
    fn ss_and_rs_publish_only_their_own_rows_in_the_second_group() {
        let (k, mut ws, mut shared) = banks(TargetArch::Sm90a);
        let l = &k.launch;
        let d_regs = || (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into();
        let (p, m) = lower(
            l,
            vec![
                WgmmaMmaAsyncSsBf16 {
                    d_regs: d_regs(),
                    desc_a: D,
                    desc_b: D,
                    n_dim: 8,
                    scale_d: false,
                    trans_a: false,
                    trans_b: false,
                },
                WgmmaMmaAsyncRsBf16 {
                    d_regs: d_regs(),
                    a_r4: [Reg32 { id: 1 }; 4],
                    desc_b: D,
                    n_dim: 8,
                    scale_d: true,
                    trans_b: false,
                },
            ],
        );
        let one = immediate(1.0_f32.to_bits()).unwrap();
        let two = immediate(2.0_f32.to_bits()).unwrap();
        for w in &mut ws[4..] {
            for (lane, pairs) in w.lanes.iter_mut().zip(&mut w.pairs) {
                assert!(address::shared::install_base(l, &mut lane.addr, R, 7));
                for op in [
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
                        dst_rd: D,
                        src_r: R,
                    },
                    OrB64Imm {
                        dst_rd: D,
                        src_rd: D,
                        imm64: 0x0010_0008_0000,
                    },
                ] {
                    assert!(address::shared::step(l, &mut lane.addr, &op));
                }
                assert!(address::shared::install_packed(
                    &mut lane.addr,
                    Reg32 { id: 1 }
                ));
                pairs[1] = Some([two; 2]);
            }
        }
        for start in [0, 32, 64, 96] {
            let rows = std::array::from_fn::<_, 32, _>(|i| (7, 16 * (start + i as u32)));
            assert!(shared.store(&rows, &[[one; 8]; 32], 0));
        }
        let ss = step(&p, l, &m, 4, &mut ws[4..], &mut shared, 1)
            .unwrap()
            .unwrap();
        assert_eq!(ss.a.len(), 128);
        assert_eq!(ss.b, ss.a[..16]);
        let rs = step(&p, l, &m, 4, &mut ws[4..], &mut shared, 1)
            .unwrap()
            .unwrap();
        assert!(rs.a.is_empty());
        assert_eq!(rs.b, ss.b);
        let expected = immediate(48.0_f32.to_bits()).unwrap();
        for w in &ws[4..] {
            assert_eq!((w.pc, w.steps), (2, 2));
            for lane in &w.lanes {
                for d in &lane.bank {
                    assert!(affine::equivalent(d.unwrap().ideal, expected.ideal));
                }
            }
        }
        assert!(ws[..4].iter().all(|w| w.pc == 0 && w.steps == 0));
    }
}
