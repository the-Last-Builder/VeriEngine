//! A CTA bitonic sort certificate over finite (score, original index) pairs.
//! Match the normalized instructions, not names or the requested output. The
//! memory, race, and numeric checkers still see the entire unrolled network.

use super::{
    BinaryMathOp, ExprReduceKind, IdxExpr, LiftCtx, LiftState, Operand, PtxInst, RegState,
    SmemRegionContent, SmemSpan, TensorExpr, TopKOutputKind, TopKTieBreak, eval_inst, eval_operand,
    expr_mentions_var, has_opaque, subst_var,
};
use crate::ptx::VarTable;
use crate::ptx::cfg::BasicBlock;
use crate::spec::NumericsMode;
use std::collections::BTreeSet;

/// Snapshot each initialization source at its store, before the register can be reused.
pub(super) fn eval_block(bb: &BasicBlock, state: &mut LiftState, ctx: &mut LiftCtx<'_>) {
    let block: Vec<_> = bb.insts(&ctx.lowered.entry).collect();
    let split = block
        .iter()
        .position(|i| i.opcode == "bar")
        .unwrap_or(block.len());
    let (prefix, network) = block.split_at(split);
    let mut stores = Vec::new();
    let mut remaining = prefix;
    while let Some((&inst, tail)) = remaining.split_first() {
        if inst.opcode == "shfl"
            && let Some(consumed) = lift_stripe_reduction(remaining, state, ctx)
        {
            remaining = &remaining[consumed..];
            continue;
        }
        remaining = tail;
        if inst.opcode == "st"
            && inst.has_modifier("shared")
            && let Some(src) = inst.operands.get(1)
        {
            stores.push((inst, eval_operand(src, state, &ctx.lowered.var_table)));
        }
        eval_inst(inst, state, ctx, true);
    }
    let consumed = lift_network(prefix, network, &stores, state, ctx).unwrap_or(0);
    for &inst in &network[consumed..] {
        eval_inst(inst, state, ctx, true);
    }
}

/// After binding the varying coordinate, no other lane-dependent symbols may
/// escape the reduction (for instance a separate warp ID in the row address).
fn single_axis(expr: &TensorExpr, axis: u32, vars: &VarTable) -> bool {
    has_opaque(expr).is_none()
        && !vars.all().iter().any(|v| {
            v.id != axis
                && !IdxExpr::var(v.id).is_cta_uniform(vars)
                && expr_mentions_var(expr, v.id)
        })
}

/// A complete butterfly over eight coalesced stripes per lane. Each XOR
/// doubles the covered lane set, exactly once per bit. Only expose the final
/// aggregate: in particular a shuffle scratch register is not a local score.
fn lift_stripe_reduction(
    block: &[&PtxInst],
    state: &mut LiftState,
    ctx: &mut LiftCtx<'_>,
) -> Option<usize> {
    let vars = &ctx.lowered.var_table;
    if !state.unconditional(vars)
        || !ctx.spec.numerics.require_finite
        || ctx.spec.numerics.mode != NumericsMode::ExactAlgebraic
        || !ctx.lowered.launch_contract.block_threads.is_multiple_of(32)
    {
        return None;
    }
    let lane = vars.id_of("laneid")?;
    let mut acc = block.first()?.operands.get(1)?;
    let Operand::Reg(src) = acc else { return None };
    let name = block.get(1)?.full_mnemonic();
    let (op, kind) = match name.as_str() {
        "max.f32" => (BinaryMathOp::Max, ExprReduceKind::Max),
        "add.f32" => (BinaryMathOp::Add, ExprReduceKind::Sum),
        _ => return None,
    };
    let mut first = &state.regs.get(src)?.expr;
    let mut stripes = Vec::new();
    for _ in 1..8 {
        let TensorExpr::Binary {
            op: combine,
            lhs,
            rhs,
        } = first
        else {
            return None;
        };
        if *combine != op {
            return None;
        }
        stripes.push(rhs.as_ref());
        first = lhs;
    }
    if !single_axis(first, lane, vars)
        || stripes.into_iter().zip((1..8).rev()).any(|(term, j)| {
            *term
                != subst_var(
                    first,
                    lane,
                    &IdxExpr::var(lane).add(&IdxExpr::constant(32 * j)),
                )
        })
    {
        return None;
    }
    let mut cursor = Cursor {
        remaining: block,
        written: BTreeSet::new(),
    };
    for d in [16, 8, 4, 2, 1] {
        let [
            peer @ Operand::Reg(scratch),
            source,
            Operand::ImmInt(distance),
            Operand::ImmInt(31),
            Operand::ImmInt(0xffff_ffff),
        ] = cursor.take("shfl.sync.bfly.b32")?
        else {
            return None;
        };
        if source != acc || peer == acc || *distance != d {
            return None;
        }
        cursor.written.insert(scratch);
        acc = cursor.def(&name, &[acc, peer])?;
    }
    let Operand::Reg(dst) = acc else { return None };
    if cursor.written.iter().any(|&r| state.regs.contains_key(r)) {
        return None;
    }
    let bound_id = ctx.fresh_bound_id();
    state.regs.insert(
        dst.clone(),
        RegState::from_expr(TensorExpr::Reduce {
            kind,
            bound_id,
            lo: IdxExpr::zero(),
            hi: IdxExpr::constant(256),
            step: 1,
            body: Box::new(subst_var(first, lane, &IdxExpr::bound(bound_id))),
        }),
    );
    Some(block.len() - cursor.remaining.len())
}

/// The network's address inputs and the published column IDs must be direct
/// definitions. A general arithmetic expression which happens to lift to the
/// same integer is not evidence for a 32-bit register's exact bit pattern.
fn unique_def<'a>(insts: impl Iterator<Item = &'a PtxInst>, dst: &Operand) -> Option<&'a PtxInst> {
    let Operand::Reg(reg) = dst else { return None };
    let mut matched = None;
    for inst in insts {
        let Some(output) = inst.operands.first() else {
            continue;
        };
        let mut writes = false;
        output.for_each_defined_reg(|r| writes |= r == reg);
        if writes {
            if inst.guard.is_some() || output != dst || matched.is_some() {
                return None;
            }
            matched = Some(inst);
        }
    }
    matched
}

fn lift_network(
    prefix: &[&PtxInst],
    network: &[&PtxInst],
    stores: &[(&PtxInst, RegState)],
    state: &mut LiftState,
    ctx: &mut LiftCtx<'_>,
) -> Option<usize> {
    let vars = &ctx.lowered.var_table;
    let tid = vars.id_of("tid.x")?;
    let threads = ctx.lowered.launch_contract.block_threads;
    let (pairs, rest) = stores.as_chunks::<2>();
    let width = threads.checked_mul(u32::try_from(pairs.len()).ok()?)?;
    let sites = &ctx.lowered.sites;
    if !matches!(width, 256 | 512 | 1024 | 2048 | 4096)
        || !threads.is_power_of_two()
        || threads > width / 2
        || !rest.is_empty()
        || vars.var_bounds(tid)? != (0, i64::from(threads - 1))
        || !ctx.spec.numerics.require_finite
        || ctx.spec.numerics.mode != NumericsMode::ExactAlgebraic
        || !state.unconditional(vars)
        || !state.var_substs.is_empty()
        || !sites.cp_async_sites.is_empty()
        || !sites.tma_sites.is_empty()
        || !sites.atomic_sites.is_empty()
    {
        return None;
    }
    let region = |i: &PtxInst| sites.shared_sites.get(&i.site_id).map(|s| s.region_id);
    let values = region(stores.first()?.0)?;
    let indices = region(stores.get(1)?.0)?;
    if values == indices {
        return None;
    }
    let score = &stores.first()?.1.expr;
    let thread = network.get(1)?.operands.get(1)?;
    let Operand::Reg(reg) = thread else {
        return None;
    };
    let kernel = ctx.lowered;
    let mov = unique_def(
        kernel
            .cfg
            .blocks
            .iter()
            .flat_map(|bb| bb.insts(&kernel.entry)),
        thread,
    )?;
    if !single_axis(score, tid, vars)
        || state.regs.get(reg)?.idx_expr != Some(IdxExpr::var(tid))
        || mov.full_mnemonic() != "mov.u32"
        || !matches!(&mov.operands[..], [_, Operand::Reg(r)] if r == "%tid.x")
    {
        return None;
    }
    for (tile, pair) in pairs.iter().enumerate() {
        let offset = i64::try_from(tile).ok()? * i64::from(threads);
        let col = IdxExpr::var(tid).add(&IdxExpr::constant(offset));
        let id = pair[1].0.operands.get(1)?;
        if offset != 0 || id != thread {
            let add = unique_def(prefix.iter().copied(), id)?;
            if add.site_id >= pair[1].0.site_id
                || add.full_mnemonic() != "add.u32"
                || !matches!(&add.operands[..], [_, src, Operand::ImmInt(n)] if src == thread && *n == offset)
            {
                return None;
            }
        }
        for ((inst, _), (name, rid)) in pair
            .iter()
            .zip([("st.shared.f32", values), ("st.shared.u32", indices)])
        {
            let site = sites.shared_sites.get(&inst.site_id)?;
            if inst.guard.is_some()
                || inst.full_mnemonic() != name
                || inst.operands.len() != 2
                || site.region_id != rid
                || site.width_bytes != 4
                || site.swizzle.is_some()
                || site.dest_rank.is_some()
                || ctx.expand_linear(&site.byte_offset, state) != col.scale(4)
            {
                return None;
            }
        }
        if pair[0].1.expr != subst_var(score, tid, &col)
            || pair[1].1.idx_expr.as_ref() != Some(&col)
        {
            return None;
        }
    }

    let base = |rid| {
        let symbol = ctx.lowered.region_names.get(&rid)?;
        // The base must be a direct, unmodified address of the initialized array.
        prefix.iter().find_map(|inst| {
            let [dst @ Operand::Reg(_), Operand::Ident(src)] = &inst.operands[..] else {
                return None;
            };
            if inst.guard.is_some() || inst.full_mnemonic() != "mov.u32" || src != symbol {
                return None;
            }
            unique_def(prefix.iter().copied(), dst)?;
            Some(dst)
        })
    };
    let arrays = [base(values)?, base(indices)?];
    let mut cursor = Cursor {
        remaining: network,
        written: BTreeSet::new(),
    };
    cursor.barrier()?;
    // By induction, each size/2 run is sorted in the opposite direction to
    // its neighbor. For any threshold in the total order their concatenation
    // has a single cyclic interval of ones. A half-cleaner compares antipodes:
    // at most half ones => one half is all zero; otherwise one half is all
    // one. The other half still has a single cyclic interval. Recursing with
    // halved strides sorts every threshold, hence the pairs themselves.
    let mut size = 2;
    let mut writes = stores.len();
    while size <= width {
        let mut stride = size / 2;
        while stride != 0 {
            for start in (0..width / 2).step_by(threads as usize) {
                cursor.exchange(thread, arrays, start, size, stride)?;
                writes += 4;
            }
            cursor.barrier()?;
            stride /= 2;
        }
        size *= 2;
    }
    // No stray updates, including writes after the final barrier. Skipped
    // definitions must be fresh so no stale register facts survive the lift.
    if sites
        .shared_sites
        .values()
        .filter(|s| s.is_store && [values, indices].contains(&s.region_id))
        .count()
        != writes
        || cursor.written.iter().any(|&reg| {
            state.regs.contains_key(reg)
                || state.pred_cmps.contains_key(reg)
                || state.known_preds.contains_key(reg)
                || state.float_preds.contains_key(reg)
        })
    {
        return None;
    }
    let bound_id = ctx.fresh_bound_id();
    let body = subst_var(score, tid, &IdxExpr::bound(bound_id));
    let hi = IdxExpr::constant(i64::from(width));
    for (rid, output) in [
        (values, TopKOutputKind::Value),
        (indices, TopKOutputKind::Index),
    ] {
        state.write_smem_slice(
            rid,
            SmemSpan::bytes(0, i64::from(width) * 4),
            SmemRegionContent::TopKArray {
                output,
                largest: true,
                tie_break: TopKTieBreak::LowerIndex,
                bound_id,
                lo: IdxExpr::zero(),
                hi: hi.clone(),
                cap: hi.clone(),
                body: body.clone(),
                stride_bytes: 4,
                base_bytes: 0,
                owner_tid_const: None,
                synced: true,
            },
        );
    }
    Some(network.len() - cursor.remaining.len())
}

struct Cursor<'a> {
    remaining: &'a [&'a PtxInst],
    written: BTreeSet<&'a str>,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, name: &str) -> Option<&'a [Operand]> {
        let (inst, rest) = self.remaining.split_first()?;
        self.remaining = rest;
        (inst.guard.is_none() && inst.full_mnemonic() == name).then_some(inst.operands.as_slice())
    }

    fn barrier(&mut self) -> Option<()> {
        (self.take("bar.sync")? == [Operand::ImmInt(0)]).then_some(())
    }

    fn def(&mut self, name: &str, args: &[&Operand]) -> Option<&'a Operand> {
        let (dst @ Operand::Reg(reg), src) = self.take(name)?.split_first()? else {
            return None;
        };
        (src.iter().eq(args.iter().copied()) && self.written.insert(reg)).then_some(dst)
    }

    fn exchange(
        &mut self,
        t: &Operand,
        [values, indices]: [&Operand; 2],
        start: u32,
        size: u32,
        stride: u32,
    ) -> Option<()> {
        let imm = |n: u32| Operand::ImmInt(i64::from(n));
        let mem = |addr: &Operand| Operand::Mem {
            base: addr.to_string(),
            offset: 0,
        };
        // p = start + tid ranges over [0, width/2) exactly once. Inserting a
        // zero at the stride bit is bijective onto all lower endpoints a.
        // start and tid occupy disjoint bits, so the insertion splits as below.
        let hi = self.def("shr.u32", &[t, &imm(stride.trailing_zeros())])?;
        // Both 2*stride*hi + lo and stride*hi + tid insert the zero bit.
        let local = if self.remaining.first()?.opcode == "and" {
            let lo = self.def("and.b32", &[t, &imm(stride - 1)])?;
            self.def("mad.lo.u32", &[hi, &imm(2 * stride), lo])?
        } else {
            self.def("mad.lo.u32", &[hi, &imm(stride), t])?
        };
        let base = start + (start & !(stride - 1));
        let a = self.def("add.u32", &[local, &imm(base)])?;
        let av = self.def("mad.lo.u32", &[a, &imm(4), values])?;
        let ai = self.def("mad.lo.u32", &[a, &imm(4), indices])?;
        let bv = self.def("add.u32", &[av, &imm(4 * stride)])?;
        let bi = self.def("add.u32", &[ai, &imm(4 * stride)])?;
        let x = self.def("ld.shared.f32", &[&mem(av)])?;
        let i = self.def("ld.shared.u32", &[&mem(ai)])?;
        let y = self.def("ld.shared.f32", &[&mem(bv)])?;
        let j = self.def("ld.shared.u32", &[&mem(bi)])?;
        let gt = self.def("setp.gt.f32", &[x, y])?;
        let eq = self.def("setp.eq.f32", &[x, y])?;
        let lt = self.def("setp.lt.u32", &[i, j])?;
        let tie = self.def("and.pred", &[eq, lt])?;
        let better = self.def("or.pred", &[gt, tie])?;
        // size > stride, so a's size bit is p's size/2 bit. When start
        // supplies that bit, tid cannot set it and the run is ascending.
        let bit = self.def("and.b32", &[t, &imm(size - 1)])?;
        let direction = if start & (size / 2) == 0 {
            "setp.lt.u32"
        } else {
            "setp.eq.u32"
        };
        let desc = self.def(direction, &[bit, &imm(size / 2)])?;
        let swap = self.def("xor.pred", &[better, desc])?;
        let first = self.def("selp.f32", &[y, x, swap])?;
        let first_id = self.def("selp.u32", &[j, i, swap])?;
        let last = self.def("selp.f32", &[x, y, swap])?;
        let last_id = self.def("selp.u32", &[i, j, swap])?;
        for (name, addr, value) in [
            ("st.shared.f32", av, first),
            ("st.shared.u32", ai, first_id),
            ("st.shared.f32", bv, last),
            ("st.shared.u32", bi, last_id),
        ] {
            if self.take(name)? != [mem(addr), value.clone()] {
                return None;
            }
        }
        Some(())
    }
}
