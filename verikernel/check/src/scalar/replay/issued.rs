//! A nonterminal fetch that neither synchronizes nor accesses shared storage.
use super::*;
use banks::Warp;
use fragments::values;
use verikernel_model::launch::placement;
use verikernel_model::satisfaction::{
    grid::joint,
    grouped::{
        barrier::{self, Cta},
        publication::*,
        realization::*,
        work,
    },
};
use verikernel_model::warp::{
    self,
    rounds::{self, words},
};
use verimath_check::graph::formula::*;

verus! {

pub(super) closed spec fn transfer(k: &Prepared, u: int, a: &Warp, d: &Warp) -> bool {
    &&& a.pc < k.module.lines@.len()
    &&& d.steps == a.steps + 1 && d.coords == a.coords
    &&& d.lanes@.len() == 32 && d.pairs@.len() == 32
    &&& exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger] bank@ == a.pairs@
    &&& exists|next: &[Vec<Option<[Float; 2]>>]| #[trigger] next@ == d.pairs@
    &&& match k.module.lines@[a.pc as int] {
        FlatPtxLine::Ret => false,
        FlatPtxLine::Inst { inst } if inst is BarSync || inst is LdMatrixX4B16
            || inst is StMatrixX4B16 => false,
        FlatPtxLine::Inst { inst } if inst is SmemBase => d.pc == a.pc + 1 && base::transfer(
            &k.launch,
            a.lanes@,
            d.lanes@,
            a.pairs@,
            d.pairs@,
            inst,
        ),
        FlatPtxLine::Inst { inst } if inst is CvtRnBf16x2F32 || inst is MmaSyncBf16M16N8K16 => {
            &&& d.pc == a.pc + 1
            &&& forall|bank: &[Vec<Option<[Float; 2]>>], next: &[Vec<Option<[Float; 2]>>]|
                #![trigger bank@,next@]
                bank@ == a.pairs@ && next@ == d.pairs@ ==> numerical::transfer(
                    k.launch.target_arch,
                    a.lanes@,
                    d.lanes@,
                    bank,
                    next,
                    inst,
                )
        },
        _ => group::placed::transfer(k, u, a.lanes@, d.lanes@, a.pairs@, d.pairs@, a.pc, d.pc),
    }
}

pub(super) fn advance(guide: &mut Guide, k: &Prepared, a: &mut Warp, Ghost(u): Ghost<int>) -> (out:
    Result<(), Stop>)
    requires
        old(guide).sound(&k.contract),
        k.jumps.bound(k.module.lines@),
        forall|i: int|
            0 <= i < 32 ==> #[trigger] old(a).coords@[i] == thread_coords(
                &k.launch,
                (u * 32 + i) as nat,
            ),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> {
            &&& transfer(k, u, old(a), final(a))
            &&& final(a).lanes@.len() == 32 && final(a).pairs@.len() == 32
            &&& final(a).coords == old(a).coords && final(a).steps == old(a).steps + 1
        },
{
    let pc = a.pc;
    if pc >= k.module.lines.len() {
        return Err(Stop::MissingReturn);
    }
    if a.steps == usize::MAX {
        return Err(Stop::Budget { pc, steps: a.steps });
    }
    if a.lanes.len() != 32 || a.pairs.len() != 32 {
        return Err(Stop::Control { pc });
    }
    let _before = a.pairs.as_slice();
    assert(exists|bank: &[Vec<Option<[Float; 2]>>]| #[trigger] bank@ == a.pairs@);
    let dest = match &k.module.lines[pc] {
        FlatPtxLine::Ret
        | FlatPtxLine::Inst {
            inst: KernelInst::BarSync
            | KernelInst::LdMatrixX4B16 { .. }
            | KernelInst::StMatrixX4B16 { .. },
        } => return Err(Stop::Unsupported { pc }),
        FlatPtxLine::Inst { inst: inst @ KernelInst::SmemBase { .. } } => {
            if !base::advance(&k.launch, &mut a.lanes, &mut a.pairs, inst) {
                return Err(Stop::Address { pc });
            }
            pc + 1
        },
        FlatPtxLine::Inst {
            inst: inst @ (KernelInst::CvtRnBf16x2F32 { .. }
            | KernelInst::MmaSyncBf16M16N8K16 { .. }),
        } => {
            if !numerical::advance(k.launch.target_arch, &mut a.lanes, &mut a.pairs, inst) {
                return Err(Stop::Float { pc });
            }
            guide.observe(&k.contract, pc, &k.shifts, &a.lanes[0].bank);
            pc + 1
        },
        _ => group::placed::advance(guide, k, &mut a.lanes, &mut a.pairs, &a.coords, pc, Ghost(u))?,
    };
    let _after = a.pairs.as_slice();
    assert(exists|next: &[Vec<Option<[Float; 2]>>]| #[trigger] next@ == a.pairs@);
    a.pc = dest;
    a.steps += 1;
    Ok(())
}

pub(super) proof fn lemma_step(
    k: &Prepared,
    b: Cta,
    front: int,
    g: int,
    u: int,
    a: &Warp,
    d: &Warp,
    inp: &InputState,
    mem: Map<int, int>,
    p: placement::Placement,
    q: Requests,
    s: Seq<int>,
    epoch: nat,
    end: Option<Option<nat>>,
    z: Live,
) -> (t: Live)
    requires
        static_vectors(&k.contract),
        b.lines == k.module.lines@,
        placement::admissible(&k.launch, p),
        execute(&k.launch, p, b, q, s) == Some(z),
        service::fresh(z),
        epochs::frontier(b, z.xs, epoch, front, end),
        0 <= front <= g < b.warps,
        ({
            let contexts = joint::members(b.contexts, g);
            &&& rounds::participants(contexts)
            &&& contexts[0].target_arch == k.launch.target_arch
            &&& forall|i: int|
                0 <= i < 32 ==> {
                    let c = #[trigger] contexts[i];
                    &&& c.coords == thread_coords(&k.launch, (u * 32 + i) as nat)
                    &&& cells::binding(&k.contract, inp, k.launch.params@, c, mem)
                }
            &&& a.ready(&k.contract, inp, &k.launch, p, contexts, z.xs[g].group.warp, z.views[g])
        }),
        a.steps == z.xs[g].group.round,
        transfer(k, u, a, d),
    ensures
        execute(&k.launch, p, b, q, s.push(g)) == Some(t),
        service(&k.launch, p, b, q, z, g) == Some(t),
        service::fresh(t),
        epochs::frontier(b, t.xs, epoch, front, end),
        t.seen == z.seen,
        forall|h: int|
            0 <= h < b.warps && h != g ==> #[trigger] t.xs[h] == z.xs[h] && t.views[h]
                == z.views[h],
        d.ready(
            &k.contract,
            inp,
            &k.launch,
            p,
            joint::members(b.contexts, g),
            t.xs[g].group.warp,
            t.views[g],
        ),
        d.steps == t.xs[g].group.round,
{
    hide(execute);
    hide(static_vectors);
    hide(barrier::fixed);
    hide(rounds::participants);
    hide(cells::binding);
    hide(placement::admissible);
    hide(placement::smem_base_step);
    hide(work::choices::resolve);
    hide(State::represents);
    hide(address::placed);
    hide(spec_state_well_formed);
    hide(values::pair);
    hide(words::advance);
    hide(rounds::ordinary);
    hide(rounds::collective);
    hide(bits);
    hide(ideals);
    epochs::lemma_peer(b, z.xs, epoch, front, end, g);
    let l = &k.launch;
    let c = joint::members(b.contexts, g);
    let x = z.xs[g];
    let w = x.group.warp;
    let v = z.views[g];
    let bank = choose|bank: &[Vec<Option<[Float; 2]>>]| #[trigger] bank@ == a.pairs@;
    let next = choose|next: &[Vec<Option<[Float; 2]>>]| #[trigger] next@ == d.pairs@;
    assert forall|other: &[Vec<Option<[Float; 2]>>]| #[trigger] other@ == d.pairs@ implies other
        == next by {
        assert(other =~= next);
    }
    assert(w.threads[0].pc == a.pc);
    assert(warp::warp_ready(b.lines, w.threads));
    assert forall|i: int| 0 <= i < 32 implies #[trigger] d.coords@[i] == c[i].coords by {
        assert(a.lanes@[i].represents(
            &k.contract,
            inp,
            c[i],
            w.threads[i],
            w.ideals[i],
            w.traces[i],
        ));
    }
    match b.lines[a.pc as int] {
        FlatPtxLine::Inst { inst } if inst is SmemBase || inst is CvtRnBf16x2F32
            || inst is MmaSyncBf16M16N8K16 => {
            assert(barrier::at_work(b, g, x));
            let y = if inst is SmemBase {
                let post = base::lemma_step(
                    &k.contract,
                    l,
                    p,
                    inp,
                    b.lines,
                    c,
                    w,
                    v,
                    a.lanes@,
                    d.lanes@,
                    bank,
                    next,
                    inst,
                );
                work::Reply { warp: post, packed: words::advance(b.lines, w, v), event: None }
            } else {
                numerical::lemma_step(
                    &k.contract,
                    l,
                    p,
                    inp,
                    a.lanes@,
                    d.lanes@,
                    bank,
                    next,
                    inst,
                    b.lines,
                    c,
                    w,
                    v,
                    q((g, x.group.round)),
                )
            };
            assert(d.ready(&k.contract, inp, l, p, c, y.warp, y.packed));
            assert(clear(z.seen, epoch, Set::empty(), Set::empty()));
            service::lemma_work(b, l, p, q, s, epoch, front, g, end, z, y)
        },
        _ => {
            let post = group::placed::lemma_step(
                k,
                u,
                a.lanes@,
                d.lanes@,
                bank,
                next,
                a.pc,
                d.pc,
                x.group.round,
                inp,
                c,
                mem,
                p,
                w,
                v,
            );
            assert(d.ready(&k.contract, inp, l, p, c, post, words::advance(b.lines, w, v)));
            service::lemma_regular(b, l, p, q, s, epoch, front, g, end, z, post)
        },
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        address::shared::relative,
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::{CoreSharedDecl, SharedElemKind, TargetArch};
    use FlatPtxLine::*;
    use KernelInst::*;

    const R: Reg32 = Reg32 { id: 0 };
    const F: RegF32 = RegF32 { id: 0 };

    fn prepared(lines: Vec<FlatPtxLine>) -> Prepared {
        let (s, l) = inputs(TargetArch::Sm90a);
        let p = program(vec![LoadParamU64 {
            dst_rd: Reg64 { id: 0 },
            param_id: 1,
        }]);
        let mut k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        k.launch.block[0] = 32;
        k.launch.shared_regions.push(CoreSharedDecl {
            region_id: 7,
            name: b"x".to_vec(),
            align_bytes: 16,
            elem_bytes: 1,
            count: 16,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        });
        k.launch.static_smem_bytes = 16;
        k.launch.max_smem_limit = 16;
        k.jumps = control::build(&lines).unwrap();
        k.module.lines = lines;
        k
    }

    #[test]
    fn branch_skips_barrier_and_base_retires_packed_register() {
        let k = prepared(vec![
            Inst {
                inst: MovF32 {
                    dst_f: F,
                    src_f32: F32Operand::Bits { bits: 0x3f80_0000 },
                },
            },
            Branch { target_label: 1 },
            Inst { inst: BarSync },
            Label { id: 1 },
            Inst {
                inst: CvtRnBf16x2F32 {
                    dst_r: R,
                    hi_f: F,
                    lo_f: F,
                },
            },
            Inst {
                inst: SmemBase {
                    dst_r: R,
                    region_id: 7,
                },
            },
            Ret,
        ]);
        let mut a = Warp::new(&k, 0).unwrap();
        let mut guide = Guide::empty();
        for (step, pc) in [1, 3, 4, 5].into_iter().enumerate() {
            advance(&mut guide, &k, &mut a, Ghost::assume_new()).unwrap();
            assert_eq!((a.pc, a.steps), (pc, step + 1));
        }
        assert!(a.pairs.iter().all(|row| row[0].is_some()));
        advance(&mut guide, &k, &mut a, Ghost::assume_new()).unwrap();
        assert_eq!((a.pc, a.steps), (6, 5));
        for (lane, row) in a.lanes.iter().zip(&a.pairs) {
            assert!(row[0].is_none());
            assert_eq!(relative(&k.launch, &lane.addr, R, 16), Some((7, 0)));
        }
    }

    #[test]
    fn rejects_other_services_exhausted_counters_and_missing_rows() {
        let k = prepared(vec![
            Inst { inst: BarSync },
            Inst {
                inst: LdMatrixX4B16 {
                    dst_r4: [R; 4],
                    addr_r: R,
                    trans: false,
                },
            },
            Inst {
                inst: StMatrixX4B16 {
                    vals_r4: [R; 4],
                    addr_r: R,
                    trans: false,
                },
            },
            Ret,
            Label { id: 1 },
        ]);
        let mut a = Warp::new(&k, 0).unwrap();
        let issue = |a: &mut Warp| advance(&mut Guide::empty(), &k, a, Ghost::assume_new());
        for pc in 0..4 {
            a.pc = pc;
            assert_eq!(issue(&mut a), Err(Stop::Unsupported { pc }));
        }
        a.pc = usize::MAX;
        assert_eq!(issue(&mut a), Err(Stop::MissingReturn));
        a.pc = 4;
        a.steps = usize::MAX;
        assert_eq!(
            issue(&mut a),
            Err(Stop::Budget {
                pc: 4,
                steps: usize::MAX
            })
        );
        a.steps = 0;
        a.pairs.pop();
        assert_eq!(issue(&mut a), Err(Stop::Control { pc: 4 }));
    }
}
