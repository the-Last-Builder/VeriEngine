//! Hold the first outstanding collective while its peers catch up in bank order.
//! A common PC selects a window; it does not establish dynamic participation.
use super::{banks::Warp, *};
use verikernel_model::satisfaction::grouped::barrier::warpgroup;

verus! {

/// Some means a packet; the bit distinguishes joint issue from a local proxy fence.
pub(in crate::scalar) fn classify(inst: &KernelInst) -> (out: Option<bool>)
    ensures
        out is Some <==> warpgroup::collective(*inst) || *inst is FenceProxyAsyncSharedCta,
        out == Some(true) <==> warpgroup::collective(*inst),
        out == Some(false) <==> *inst is FenceProxyAsyncSharedCta,
{
    match inst {
        KernelInst::FenceProxyAsyncSharedCta => Some(false),
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. }
        | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { .. } => Some(true),
        _ => None,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Pick {
    pub active: usize,
    pub width: usize,
    pub packet: bool,
}

impl Pick {
    pub(super) open spec fn valid(&self, m: &VerifiedPtxModule, ws: &[Warp], front: usize) -> bool {
        let g = self.active as int;
        let pc = ws[g].pc;
        let line = m.lines@[pc as int];
        let op = line->Inst_inst;
        &&& front <= g
        &&& self.width == 1 || self.width == 4
        &&& g + self.width <= ws.len()
        &&& pc < m.lines.len()
        &&& forall|h: int| g <= h < g + self.width ==> (#[trigger] ws[h]).pc == pc
        &&& self.packet <==> line is Inst && (warpgroup::collective(op)
            || op is FenceProxyAsyncSharedCta)
        &&& self.width == 4 <==> line is Inst && warpgroup::collective(op)
        &&& self.width == 4 ==> g == front && warpgroup::leader(g) == g
        &&& g != front ==> {
            let held = ws[front as int].pc;
            let first = m.lines@[held as int];
            &&& warpgroup::leader(front as int) == front && front + 4 <= ws.len()
            &&& g < front + 4 && pc != held && held < m.lines.len()
            &&& first is Inst && warpgroup::collective(first->Inst_inst)
            &&& forall|h: int| front <= h < g ==> (#[trigger] ws[h]).pc == held
            &&& !(line is Ret) && !(line matches FlatPtxLine::Inst { inst: KernelInst::BarSync })
        }
    }
}

fn window(m: &VerifiedPtxModule, ws: &[Warp], front: usize, remaining: &mut usize) -> (out: Result<
    Pick,
    (usize, Stop),
>)
    requires
        front < ws.len(),
    ensures
        out is Ok ==> out->Ok_0.valid(m, ws, front),
        out is Ok ==> *final(remaining) + 32 * out->Ok_0.width == *old(remaining),
        out is Err ==> front <= out->Err_0.0 < ws.len() && *final(remaining) == *old(remaining),
{
    let a = &ws[front];
    let pc = a.pc;
    if *remaining < 32 {
        return Err((front, Stop::Budget { pc, steps: a.steps }));
    }
    if pc >= m.lines.len() {
        return Err((front, Stop::MissingReturn));
    }
    let kind = match &m.lines[pc] {
        FlatPtxLine::Inst { inst } => classify(inst),
        _ => None,
    };
    if !matches!(kind, Some(true)) {
        *remaining -= 32;
        return Ok(Pick { active: front, width: 1, packet: kind.is_some() });
    }
    if front % 4 != 0 || ws.len() - front < 4 {
        return Err((front, Stop::Control { pc }));
    }
    let mut active = front + 1;
    while active < front + 4
        invariant
            front < active <= front + 4 <= ws.len(),
            warpgroup::leader(front as int) == front,
            ws[front as int].pc == pc < m.lines.len(),
            m.lines@[pc as int] is Inst,
            warpgroup::collective(m.lines@[pc as int]->Inst_inst),
            32 <= *remaining == *old(remaining),
            forall|h: int| front <= h < active ==> (#[trigger] ws[h]).pc == pc,
        decreases front + 4 - active,
    {
        let next = ws[active].pc;
        if next != pc {
            if next >= m.lines.len() {
                return Err((active, Stop::MissingReturn));
            }
            let packet = match &m.lines[next] {
                FlatPtxLine::Ret | FlatPtxLine::Inst { inst: KernelInst::BarSync } => {
                    return Err((active, Stop::Control { pc: next }));
                },
                FlatPtxLine::Inst { inst } => match classify(inst) {
                    Some(true) => return Err((active, Stop::Control { pc: next })),
                    Some(false) => true,
                    None => false,
                },
                _ => false,
            };
            *remaining -= 32;
            return Ok(Pick { active, width: 1, packet });
        }
        active += 1;
    }
    if *remaining < 128 {
        return Err((front, Stop::Budget { pc, steps: a.steps }));
    }
    *remaining -= 128;
    Ok(Pick { active: front, width: 4, packet: true })
}

pub(super) fn select(k: &Prepared, ws: &[Warp], front: usize, remaining: &mut usize) -> (out:
    Result<Pick, (usize, Stop)>)
    requires
        front < ws.len(),
    ensures
        out is Ok ==> out->Ok_0.valid(&k.module, ws, front),
        out is Ok ==> *final(remaining) + 32 * out->Ok_0.width == *old(remaining),
        out is Err ==> front <= out->Err_0.0 < ws.len() && *final(remaining) == *old(remaining),
{
    window(&k.module, ws, front, remaining)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::operands::validate_program_regs_and_arch;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        emit::lower_ptx, launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::{CmpOp, TargetArch};
    use KernelInst::*;

    const R: Reg32 = Reg32 { id: 0 };

    fn banks() -> (Prepared, Vec<Warp>) {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 256;
        let p = program(vec![LoadParamU64 {
            dst_rd: Reg64 { id: 0 },
            param_id: 1,
        }]);
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        let (ws, _) = witness::begin(&k, 0).unwrap();
        (k, ws)
    }

    // Lower the packet program separately: scalar admission does not accept WGMMA.
    fn module(k: &Prepared) -> VerifiedPtxModule {
        let mut p = program(vec![
            FenceProxyAsyncSharedCta,
            WgmmaFence,
            WgmmaCommitGroup,
            WgmmaWaitGroup { max_pending: 0 },
            BarSync,
            MovU32 {
                dst_r: R,
                src_u32: U32Operand::Imm { val: 0 },
            },
            SetpU32 {
                dst_p: Pred { id: 0 },
                op: CmpOp::Lt,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        ]);
        p.reg_p_count = 1;
        p.body.push(KernelStmt::If {
            site_id: 70,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::Inst {
                site_id: 71,
                inst: MovU32 {
                    dst_r: R,
                    src_u32: U32Operand::Imm { val: 1 },
                },
            }],
            else_body: vec![],
        });
        validate_program_regs_and_arch(&p, &k.launch).unwrap();
        lower_ptx(&k.launch, &p).unwrap()
    }

    fn single(active: usize, packet: bool) -> Pick {
        Pick {
            active,
            width: 1,
            packet,
        }
    }

    #[test]
    fn front_charges_return_and_preserves_budget_precedence() {
        let (k, mut ws) = banks();
        let mut fuel = 64;
        for pc in [0, 1] {
            ws[3].pc = pc;
            assert_eq!(select(&k, &ws, 3, &mut fuel), Ok(single(3, false)));
        }
        assert_eq!(fuel, 0);
        ws[3].pc = 2;
        ws[3].steps = 9;
        fuel = 31;
        assert_eq!(
            select(&k, &ws, 3, &mut fuel),
            Err((3, Stop::Budget { pc: 2, steps: 9 }))
        );
        assert_eq!(fuel, 31);
        fuel = 32;
        assert_eq!(select(&k, &ws, 3, &mut fuel), Err((3, Stop::MissingReturn)));
        assert_eq!(fuel, 32);
    }

    #[test]
    fn first_lagging_peer_can_fetch_control_or_proxy_without_moving_front() {
        let (k, mut ws) = banks();
        let m = module(&k);
        let mut fuel = 32;
        assert_eq!(window(&m, &ws, 5, &mut fuel), Ok(single(5, true)));
        assert_eq!(fuel, 0);
        ws[4].pc = 1;
        ws[5].pc = 1;
        for pc in (5..m.lines.len() - 1).chain([0]) {
            ws[6].pc = pc;
            fuel = 32;
            assert_eq!(window(&m, &ws, 4, &mut fuel), Ok(single(6, pc == 0)));
            assert_eq!(fuel, 0);
        }
        ws[6].pc = 1;
        fuel = 32;
        assert_eq!(window(&m, &ws, 4, &mut fuel), Ok(single(7, true)));
        assert_eq!(fuel, 0);
    }

    #[test]
    fn collective_charges_only_a_complete_window_even_at_unequal_rounds() {
        let (k, mut ws) = banks();
        let m = module(&k);
        for pc in 1..=3 {
            for (i, w) in ws[4..].iter_mut().enumerate() {
                w.pc = pc;
                w.steps = 12 + i;
            }
            for limit in [32, 127] {
                let mut fuel = limit;
                assert_eq!(
                    window(&m, &ws, 4, &mut fuel),
                    Err((4, Stop::Budget { pc, steps: 12 }))
                );
                assert_eq!(fuel, limit);
            }
            let mut fuel = 128;
            assert_eq!(
                window(&m, &ws, 4, &mut fuel),
                Ok(Pick {
                    active: 4,
                    width: 4,
                    packet: true
                })
            );
            assert_eq!(fuel, 0);
        }
    }

    #[test]
    fn stalls_report_the_first_obstruction_without_spending_fuel() {
        let (k, mut ws) = banks();
        let m = module(&k);
        let mut fuel = 128;
        ws[1].pc = 1;
        ws[4].pc = 1;
        ws[5].pc = 1;
        for (front, end) in [(1, 8), (4, 7)] {
            assert_eq!(
                window(&m, &ws[..end], front, &mut fuel),
                Err((front, Stop::Control { pc: 1 }))
            );
        }
        for pc in [2, 4, m.lines.len() - 1] {
            ws[6].pc = pc;
            assert_eq!(
                window(&m, &ws, 4, &mut fuel),
                Err((6, Stop::Control { pc }))
            );
        }
        ws[6].pc = m.lines.len();
        assert_eq!(window(&m, &ws, 4, &mut fuel), Err((6, Stop::MissingReturn)));
        assert_eq!(fuel, 128);
        assert_eq!(window(&m, &ws, 0, &mut fuel), Ok(single(0, true)));
    }
}
