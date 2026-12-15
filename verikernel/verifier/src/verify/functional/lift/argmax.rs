//! A partition proof for strided CTA ArgMax. Each lane first owns one residue
//! class modulo blockDim.x. After publication each lane owns one whole warp.
//! Keep the exact set for *each* lane, including out-of-range `shfl.down`
//! (self), so a missing stage or mismatched score/index exchange cannot pass.

use super::{
    FloatPred, LiftCtx, LiftState, Operand, PtxInst, RegState, SmemRegionContent, VarTable,
};
use crate::verify::functional::expr::{
    ExprReduceKind, IdxExpr, TensorExpr, TopKOutputKind, TopKTieBreak, idx_atomic_var, subst_var,
};
use crate::verify::functional::topk::RegisterTopKResult;
use std::rc::Rc;
use verikernel_core::ir::CmpOp;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Winners {
    result: Rc<TensorExpr>,
    warps: u32,
    across_warps: bool,
    masks: [u32; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ArgMaxTrack {
    Winner(TopKOutputKind, Winners),
    MinIndex(Winners, Winners),
    TieIndex(Winners, Winners),
}

impl Winners {
    fn merge(&self, other: &Self) -> Option<Self> {
        if self.result != other.result
            || self.warps != other.warps
            || self.across_warps != other.across_warps
        {
            return None;
        }
        Some(Self {
            masks: std::array::from_fn(|i| self.masks[i] | other.masks[i]),
            ..self.clone()
        })
    }
}

impl ArgMaxTrack {
    fn reg(self) -> RegState {
        let mut rv = RegState::opaque("incomplete parallel ArgMax");
        rv.argmax_track = Some(Box::new(self));
        rv
    }

    fn winner(rv: &RegState, kind: TopKOutputKind) -> Option<&Winners> {
        let Self::Winner(port, w) = rv.argmax_track.as_deref()? else {
            return None;
        };
        (*port == kind).then_some(w)
    }

    pub(super) fn seed(
        regs: &RegisterTopKResult,
        iv: u32,
        step: i64,
        bid: u32,
        state: &LiftState,
        vars: &VarTable,
    ) -> Option<(RegState, RegState)> {
        if !regs.largest
            || regs.tie_break != TopKTieBreak::LowerIndex
            || !state.unconditional(vars)
            || vars.var_bounds(vars.id_of("tid.y")?)? != (0, 0)
            || vars.var_bounds(vars.id_of("tid.z")?)? != (0, 0)
        {
            return None;
        }
        let warps = u32::try_from(step / 32).ok()?;
        if !warps.is_power_of_two() || warps > 32 {
            return None;
        }
        let tid = vars.id_of("tid.x")?;
        let body = subst_var(&regs.body, iv, &IdxExpr::bound(bid).sub(&IdxExpr::var(tid)));
        let TensorExpr::Load { coords, .. } = &body else {
            return None;
        };
        // Subtracting tid must remove *all* lane dependence. Bound is the
        // absolute axis index returned by the paired selection, not a trip ID.
        if coords
            .iter()
            .any(|c| !c.subst_bound(bid, &IdxExpr::zero()).is_cta_uniform(vars))
        {
            return None;
        }
        let result = Rc::new(TensorExpr::Reduce {
            kind: ExprReduceKind::ArgMax,
            bound_id: bid,
            lo: regs.lo.clone(),
            hi: regs.hi.clone(),
            step: 1,
            body: Box::new(body),
        });
        let w = Winners {
            result,
            warps,
            across_warps: false,
            masks: std::array::from_fn(|i| 1 << i),
        };
        Some((
            Self::Winner(TopKOutputKind::Value, w.clone()).reg(),
            Self::Winner(TopKOutputKind::Index, w).reg(),
        ))
    }

    /// The one-warp degenerate partition assigns the raw lane index and its
    /// score directly, without a strided loop. Only attach the index to a
    /// singleton (not a shuffled or already-reduced) score partition.
    pub(super) fn seed_warp(
        rv: &RegState,
        state: &LiftState,
        ctx: &mut LiftCtx<'_>,
    ) -> Option<Self> {
        let vars = &ctx.lowered.var_table;
        let tid = vars.id_of("tid.x")?;
        if ctx.lowered.launch_contract.block_threads != 32
            || vars.var_bounds(tid)? != (0, 31)
            || !state.unconditional(vars)
            || rv.shfl_bfly_xor.is_some()
            || ctx.spec.numerics.mode != crate::spec::NumericsMode::ExactAlgebraic
            || !ctx.spec.numerics.require_finite
            || !state.track_topk
        {
            return None;
        }
        let masks = std::array::from_fn(|i| 1 << i);
        if rv.idx_expr == Some(IdxExpr::var(tid)) {
            let w = state
                .regs
                .values()
                .filter_map(|r| Self::winner(r, TopKOutputKind::Value))
                .find(|w| w.warps == 1 && !w.across_warps && w.masks == masks)?;
            return Some(Self::Winner(TopKOutputKind::Index, w.clone()));
        }
        let TensorExpr::Load { coords, .. } = &rv.expr else {
            return None;
        };
        if rv.load_width_bytes != Some(4)
            || !coords.iter().any(|c| *c == IdxExpr::var(tid))
            || coords
                .iter()
                .any(|c| !c.subst_var(tid, &IdxExpr::zero()).is_cta_uniform(vars))
        {
            return None;
        }
        let bid = ctx.fresh_bound_id();
        let result = Rc::new(TensorExpr::Reduce {
            kind: ExprReduceKind::ArgMax,
            bound_id: bid,
            lo: IdxExpr::zero(),
            hi: IdxExpr::constant(32),
            step: 1,
            body: Box::new(subst_var(&rv.expr, tid, &IdxExpr::bound(bid))),
        });
        Some(Self::Winner(
            TopKOutputKind::Value,
            Winners {
                result,
                warps: 1,
                across_warps: false,
                masks,
            },
        ))
    }

    pub(super) fn shuffle(
        &self,
        inst: &PtxInst,
        state: &LiftState,
        vars: &VarTable,
    ) -> Option<RegState> {
        let Self::Winner(port, w) = self else {
            return None;
        };
        let [
            Operand::Reg(_),
            _,
            Operand::ImmInt(d),
            Operand::ImmInt(31),
            Operand::ImmInt(0xffffffff),
        ] = inst.operands.as_slice()
        else {
            return None;
        };
        if !state.unconditional(vars)
            || inst.guard.is_some()
            || !inst.has_modifier("sync")
            || !inst.has_modifier("b32")
            || !(1..32).contains(d)
        {
            return None;
        }
        let d = *d as usize;
        let masks = if inst.has_modifier("bfly") {
            std::array::from_fn(|i| w.masks[i ^ d])
        } else if inst.has_modifier("down") {
            std::array::from_fn(|i| w.masks.get(i + d).copied().unwrap_or(w.masks[i]))
        } else {
            return None;
        };
        Some(Self::Winner(*port, Winners { masks, ..w.clone() }).reg())
    }

    pub(super) fn compare(a: &RegState, b: &RegState) -> Option<Box<(Winners, Winners)>> {
        Some(Box::new((
            Self::winner(a, TopKOutputKind::Value)?.clone(),
            Self::winner(b, TopKOutputKind::Value)?.clone(),
        )))
    }

    pub(super) fn maximum(a: &RegState, b: &RegState) -> Option<RegState> {
        let (lhs, rhs) = *Self::compare(a, b)?;
        Some(Self::Winner(TopKOutputKind::Value, lhs.merge(&rhs)?).reg())
    }

    pub(super) fn min_index(a: &RegState, b: &RegState) -> Option<RegState> {
        Some(
            Self::MinIndex(
                Self::winner(a, TopKOutputKind::Index)?.clone(),
                Self::winner(b, TopKOutputKind::Index)?.clone(),
            )
            .reg(),
        )
    }

    // eq ? min(ia,ib) : ib, followed by gt ? ia : tie_index. The indices
    // and comparison operands must have identical contribution sets.
    pub(super) fn select(a: &RegState, b: &RegState, pred: &FloatPred) -> Option<RegState> {
        let (lhs, rhs) = pred.compared.as_deref()?;
        match (
            pred.op,
            a.argmax_track.as_deref()?,
            b.argmax_track.as_deref()?,
        ) {
            (CmpOp::Eq, Self::MinIndex(x, y), Self::Winner(TopKOutputKind::Index, z))
                if ((x == lhs && y == rhs) || (x == rhs && y == lhs)) && z == rhs =>
            {
                Some(Self::TieIndex(lhs.clone(), rhs.clone()).reg())
            }
            (CmpOp::Gt, Self::Winner(TopKOutputKind::Index, x), Self::TieIndex(y, z))
                if x == lhs && y == lhs && z == rhs =>
            {
                Some(Self::Winner(TopKOutputKind::Index, lhs.merge(rhs)?).reg())
            }
            _ => None,
        }
    }

    pub(super) fn publish(
        &self,
        offset: &IdxExpr,
        state: &LiftState,
        vars: &VarTable,
    ) -> Option<SmemRegionContent> {
        let Self::Winner(_, w) = self else {
            return None;
        };
        if w.across_warps
            || w.masks[0] != u32::MAX
            || !state.is_warp_leader_path(vars)
            || state.known_cmps.len() != 1
            || !state.execution.as_ref().is_some_and(|e| {
                e.predicates.len() == 1 && e.predicates[0].is_some() && e.loop_headers.is_empty()
            })
            || offset.normalize_atomic(vars) != idx_atomic_var(vars, "warpid")?.scale(4)
        {
            return None;
        }
        Some(SmemRegionContent::WarpWinners {
            winner: Box::new(self.clone()),
            synced: false,
        })
    }

    pub(super) fn reload(
        &self,
        offset: &IdxExpr,
        state: &LiftState,
        vars: &VarTable,
    ) -> Option<RegState> {
        let Self::Winner(port, w) = self else {
            return None;
        };
        let slot = idx_atomic_var(vars, "laneid")?.floor_mod_with_vars(i64::from(w.warps), vars);
        if !state.unconditional(vars)
            || offset.normalize_atomic(vars) != slot.scale(4).normalize_atomic(vars)
        {
            return None;
        }
        let masks = std::array::from_fn(|i| 1 << (i % w.warps as usize));
        Some(
            Self::Winner(
                *port,
                Winners {
                    masks,
                    across_warps: true,
                    ..w.clone()
                },
            )
            .reg(),
        )
    }

    pub(super) fn materialize(&self, state: &LiftState, vars: &VarTable) -> Option<TensorExpr> {
        let Self::Winner(port, w) = self else {
            return None;
        };
        let full = if w.across_warps {
            u32::MAX >> (32 - w.warps)
        } else if w.warps == 1 {
            u32::MAX
        } else {
            return None;
        };
        if w.masks[0] != full || state.proven_var_const(vars.id_of("tid.x")?) != Some(0) {
            return None;
        }
        let mut result = (*w.result).clone();
        if *port == TopKOutputKind::Value
            && let TensorExpr::Reduce { kind, .. } = &mut result
        {
            *kind = ExprReduceKind::Max;
        }
        Some(result)
    }
}

impl LiftState {
    pub(super) fn unconditional(&self, vars: &VarTable) -> bool {
        self.execution.as_ref().is_some_and(|e| {
            e.loop_headers.is_empty()
                && e.predicates.iter().all(|pred| {
                    pred.as_ref()
                        .and_then(|f| f.as_atom())
                        .is_some_and(|g| g.lhs.is_cta_uniform(vars) && g.rhs.is_cta_uniform(vars))
                })
        }) && self.active_float_guards.is_empty()
    }
}
