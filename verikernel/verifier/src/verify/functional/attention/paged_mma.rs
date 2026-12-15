//! Four warps share a 16-key tile. Prove the physical fragments, all 16
//! masked scores and every channel before the row recurrence abstracts them.

use super::super::lift::LiftCtx;
use super::vector::{buffer, dim_expr_to_smt, is_index, reg};
use crate::ptx::{CanonicalLoopShape, LoopHeaderMeta, LoweredKernel, Operand, PtxInst, Terminator};
use crate::smt::{
    SmtResult, SolverMode, check_checked_smt2_with_witness, emit_var_preamble, fmt_linear_cmp,
    fmt_linear_expr,
};
use crate::spec::{BufferAccess, LaunchBinding, ShapeDimExpr, SpecDType, TensorNode};
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{CmpOp, CoreInst, CoreStmt, SwizzleKind};

const MMA: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
const KEY: &str = "ldmatrix.sync.aligned.m8n8.x2.shared.b16";
const VALUE: &str = "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16";

struct Layout<'a> {
    lowered: &'a LoweredKernel,
    goals: Vec<String>,
    lane: String,
    warp: String,
    row: String,
    iv: String,
    len: String,
    region: u32,
}

impl<'a> Layout<'a> {
    fn new(
        ctx: &LiftCtx<'a>,
        launch: &LaunchBinding,
        node: &TensorNode,
        meta: &LoopHeaderMeta,
    ) -> Option<Self> {
        let TensorNode::Attention {
            q,
            k,
            v,
            out,
            scale,
            page_table: Some(table),
            kv_lens: Some(lens),
            out_lse,
            causal: false,
            swa_window: None,
            score_softcap: None,
            ..
        } = node
        else {
            return None;
        };
        let spec = ctx.spec;
        let (query, qr) = buffer(spec, q, SpecDType::Bf16, BufferAccess::In)?;
        let (keys, kr) = buffer(spec, k, SpecDType::Bf16, BufferAccess::In)?;
        let (values, _) = buffer(spec, v, SpecDType::Bf16, BufferAccess::In)?;
        let (output, _) = buffer(spec, out, SpecDType::F32, BufferAccess::Out)?;
        let (pages, pr) = buffer(spec, table, SpecDType::U32, BufferAccess::In)?;
        let (lengths, lr) = buffer(spec, lens, SpecDType::U32, BufferAccess::In)?;
        let [batch, hq, sq, d] = query else {
            return None;
        };
        let [count, size, heads, dk] = keys else {
            return None;
        };
        let [tokens, capacity] = pages else {
            return None;
        };
        let lr = lr?;
        // With BF16 |Q|, |K| <= 2^16 the unscaled dot is bounded by 2^40.
        // Even doubling the bound per MMA step leaves it below 2^56. A finite
        // mask <= -1e20 loses to every active score and ex2 rounds it to zero.
        if [qr?, kr?]
            .iter()
            .any(|r| !(r.min >= -65536.0 && r.max <= 65536.0))
            || *scale != 0.0625
            || keys != values
            || query != output
            || sq != "1"
            || d != "256"
            || dk != d
            || size != "4"
            || heads != "2"
            || hq != "16"
            || tokens != batch
            || lengths != std::slice::from_ref(batch)
            || lr.min < 1.0
            || lr.max > f64::from(capacity.parse::<u32>().ok()?.checked_mul(4)?)
            || lr.max > f64::from(u32::MAX - 16)
            || launch.grid != ["2", batch.as_str(), "1"]
            || launch.block != [128, 1, 1]
            || pr.is_some_and(|r| r.min < 0.0 || r.max > f64::from(u32::MAX))
        {
            return None;
        }
        if let Some(name) = out_lse
            && buffer(spec, name, SpecDType::F32, BufferAccess::Out)?.0 != &query[..3]
        {
            return None;
        }
        let lowered = ctx.lowered;
        let vars = &lowered.var_table;
        let coord = |name| Some(format!("v_{}", vars.id_of(name)?));
        let (x, y, lane, warp) = (
            coord("ctaid.x")?,
            coord("ctaid.y")?,
            coord("laneid")?,
            coord("warpid")?,
        );
        let mut ivs = meta.induction_vars.values();
        let (init, stride, id) = ivs.next()?;
        if ivs.next().is_some() || !init.terms.is_empty() || init.constant != 0 || *stride != 16 {
            return None;
        }
        let iv = format!("v_{id}");
        let reads = |buf: &str| {
            vars.all()
                .iter()
                .filter_map(|var| {
                    let r = var.array_read.as_ref()?;
                    (lowered.buffer_names.get(&r.src_buf_id)? == buf)
                        .then_some((format!("v_{}", var.id), &r.coords))
                })
                .collect::<Vec<_>>()
        };
        let len_reads = reads(lens);
        let [(len, coords)] = len_reads.as_slice() else {
            return None;
        };
        let [token] = coords.as_slice() else {
            return None;
        };
        // Check the stopping condition itself, not an implication assuming the body is reached.
        let cond = meta.cond.as_ref()?;
        if cond.op != CmpOp::Lt
            || fmt_linear_expr(&cond.lhs, "") != iv
            || fmt_linear_expr(&cond.rhs, "") != *len
        {
            return None;
        }
        let count = dim_expr_to_smt(&ShapeDimExpr::parse(count).ok()?, &spec.dims, vars)?;
        let row = format!("(+ (* 16 {y}) (* 8 {x}) (div {lane} 4))");
        let mut goals = vec![
            format!("(= {} {y})", fmt_linear_expr(token, "")),
            format!("(>= {count} 1)"),
        ];
        let page_reads = reads(table);
        if page_reads.len() != 4 || lowered.sites.cp_async_sites.len() != 8 {
            return None;
        }
        let region = lowered.sites.cp_async_sites.values().next()?.dst_region_id;
        // Use the certified IR's full innermost-first coordinates: the legacy
        // (row,col) projection alone would lose the page offset and KV head.
        let body = lowered.core_prog.body.iter().find_map(|s| match s {
            CoreStmt::Loop { body, .. } => Some(body),
            _ => None,
        })?;
        let copies: BTreeMap<_, _> = body
            .iter()
            .filter_map(|s| match s {
                CoreStmt::Inst {
                    site_id,
                    inst: CoreInst::CpAsync { src_coords, .. },
                } => Some((*site_id, src_coords)),
                _ => None,
            })
            .collect();
        for (p, (page, coords)) in page_reads.iter().enumerate() {
            let [b, index] = coords.as_slice() else {
                return None;
            };
            let rank = format!("(+ {iv} {warp} {})", p * 4);
            let pos = format!("(ite (< {rank} {len}) {rank} (- {len} 1))");
            goals.push(format!("(= {} {y})", fmt_linear_expr(b, "")));
            goals.push(format!("(= {} (div {pos} 4))", fmt_linear_expr(index, "")));
            for (name, base) in [(k, 0), (v, 16)] {
                let (&sid, cp) = lowered
                    .sites
                    .cp_async_sites
                    .iter()
                    .filter(|(_, c)| c.src_buf_name == *name)
                    .nth(p)?;
                if cp.width_elems != 8
                    || cp.dst_width_bytes != 16
                    || cp.dst_region_id != region
                    || cp.src_guard.is_some()
                    || cp.dst_swizzle.is_some()
                {
                    return None;
                }
                let [d, head, off, phys] = copies.get(&sid)?.as_slice() else {
                    return None;
                };
                // Valid pages must be unchanged; even for invalid inputs the
                // physical access must clamp to the final allocated page.
                goals.push(format!(
                    "(= {} (ite (< {page} {count}) {page} (- {count} 1)))",
                    fmt_linear_expr(phys, "")
                ));
                goals.push(format!("(= {} (mod {pos} 4))", fmt_linear_expr(off, "")));
                goals.push(format!("(= {} {x})", fmt_linear_expr(head, "")));
                goals.push(format!("(= {} (* 8 {lane}))", fmt_linear_expr(d, "")));
                goals.push(format!(
                    "(= {} (+ (* 528 (+ {warp} {})) (* 16 {lane})))",
                    fmt_linear_expr(&cp.dst_byte_offset, ""),
                    base + 4 * p
                ));
            }
        }
        Some(Self {
            lowered,
            goals,
            lane,
            warp,
            row,
            iv,
            len: len.clone(),
            region,
        })
    }

    fn matrix(&mut self, inst: &PtxInst, step: usize, half: Option<usize>) -> Option<()> {
        let s = self.lowered.sites.shared_sites.get(&inst.site_id)?;
        if s.region_id != self.region
            || s.dest_rank.is_some()
            || !matches!(s.swizzle, Some((SwizzleKind::Linear, _, _)))
        {
            return None;
        }
        // x2 address lanes 0..15 supply two 8x8 blocks. K advances in D,
        // transposed V advances in key rows, with 64 channels per warp.
        let lane = &self.lane;
        let expected = if let Some(h) = half {
            format!(
                "(+ (* 528 (mod {lane} 8)) (* 16 (div {lane} 8)) {})",
                528 * 8 * h + 32 * step
            )
        } else {
            format!(
                "(+ (* 528 {lane}) (* 128 {}) {})",
                self.warp,
                528 * 16 + 16 * step
            )
        };
        self.goals.push(format!(
            "(=> (< {lane} 16) (= {} {expected}))",
            fmt_linear_expr(&s.byte_offset, "")
        ));
        Some(())
    }
}

/// Straight-line, single-entry tile. All scratch operands must have a unique
/// reaching definition; the only multiple writes we consume are checked below
/// as complete ordered chains (QK, running max, denominator and PV).
struct Tile<'a> {
    defs: BTreeMap<&'a str, Vec<&'a PtxInst>>,
    mma: Vec<&'a PtxInst>,
    pre: BTreeSet<u32>,
    body: BTreeSet<u32>,
    stores: Vec<&'a PtxInst>,
    lse: Option<&'a PtxInst>,
}

impl<'a> Tile<'a> {
    fn collect(layout: &mut Layout<'a>, node: &TensorNode, meta: &LoopHeaderMeta) -> Option<Self> {
        let lowered = layout.lowered;
        let cfg = &lowered.cfg;
        let TensorNode::Attention {
            q,
            kv_lens: Some(lens),
            page_table: Some(table),
            out_lse,
            ..
        } = node
        else {
            return None;
        };
        let (hdr, body, exit) = (meta.header_bb, meta.body_entry, meta.exit_bb);
        if cfg.loops.len() != 1
            || cfg.blocks[0].successors() != [hdr]
            || cfg.blocks[body].successors() != [hdr]
            || !matches!(
                cfg.loop_shapes.get(&hdr),
                Some(CanonicalLoopShape::PreTested { .. })
            )
        {
            return None;
        }
        let writer = if out_lse.is_some() {
            let Terminator::CondBranch {
                guard,
                target,
                fallthrough,
                ..
            } = &cfg.blocks[exit].term
            else {
                return None;
            };
            if !guard.negated
                || cfg.blocks[*fallthrough].successors() != [*target]
                || !matches!(cfg.blocks[*target].term, Terminator::Ret)
                || cfg.blocks[*target]
                    .insts(&lowered.entry)
                    .any(|i| i.opcode != "ret")
            {
                return None;
            }
            Some(*fallthrough)
        } else {
            if !matches!(cfg.blocks[exit].term, Terminator::Ret) {
                return None;
            }
            None
        };
        let mut tile = Self {
            defs: BTreeMap::new(),
            mma: vec![],
            pre: BTreeSet::new(),
            body: BTreeSet::new(),
            stores: vec![],
            lse: None,
        };
        let mut sync = Vec::new();
        let mut src_sizes = Vec::new();
        for (bb, block) in cfg.blocks.iter().enumerate() {
            for i in block.insts(&lowered.entry) {
                if i.guard.is_some() {
                    return None;
                }
                if bb == 0 {
                    tile.pre.insert(i.site_id);
                }
                if bb == body {
                    tile.body.insert(i.site_id);
                }
                let op = i.full_mnemonic();
                match op.as_str() {
                    "ret" => continue,
                    "st.global.f32" if bb == exit => {
                        tile.stores.push(i);
                        continue;
                    }
                    "st.global.f32" if Some(bb) == writer && tile.lse.is_none() => {
                        tile.lse = Some(i);
                        continue;
                    }
                    "ld.global.u32" => {
                        let name = &lowered.sites.global_sites.get(&i.site_id)?.buf_name;
                        if !(bb == 0 && (name == q || name == lens) || bb == body && name == table)
                        {
                            return None;
                        }
                    }
                    "cp.async.cg.shared.global" if bb == body => {
                        if !sync.is_empty() {
                            return None;
                        }
                        match i.operands.as_slice() {
                            [_, _, Operand::ImmInt(16)]
                            | [_, _, Operand::ImmInt(16), Operand::ImmInt(16)] => (),
                            [_, _, Operand::ImmInt(16), size] => src_sizes.push((i, size)),
                            _ => return None,
                        }
                        continue;
                    }
                    "cp.async.commit_group" | "cp.async.wait_group" | "bar.sync" if bb == body => {
                        if op != "cp.async.commit_group"
                            && !matches!(i.operands.as_slice(), [Operand::ImmInt(0)])
                        {
                            return None;
                        }
                        sync.push(op);
                        continue;
                    }
                    KEY | VALUE if bb == body && sync.len() == 3 => (),
                    MMA if bb == body && sync.len() == 3 => tile.mma.push(i),
                    "div.rn.f32" if bb == exit => (),
                    "lg2.approx.f32" if Some(bb) == writer => (),
                    "mov.f32" | "setp.ge.u32" | "setp.ne.u32" | "shl.b32" | "mul.wide.s32"
                    | "cvt.u64.u32" => (),
                    "selp.f32" | "max.f32" | "add.f32" | "sub.f32" | "mul.f32"
                    | "ex2.approx.f32" | "ex2.approx.ftz.f32" | "shfl.sync.bfly.b32"
                    | "fma.rn.f32" | "cvt.rn.bf16x2.f32" => (),
                    _ if is_index(i) => (),
                    _ => return None,
                }
                i.operands
                    .first()?
                    .for_each_defined_reg(|r| tile.defs.entry(r).or_default().push(i));
            }
        }
        // Integer addresses and predicates are SSA except for the validated
        // loop counter. In particular an invariant load or pointer cannot be
        // overwritten near the latch and reused with stale provenance.
        for (&r, writes) in &tile.defs {
            if writes.len() > 1
                && !meta.induction_vars.contains_key(r)
                && writes.iter().any(|i| !i.has_modifier("f32"))
            {
                return None;
            }
        }
        for (copy, size) in src_sizes {
            if !matches!(
                tile.single(size, copy, "mov.u32")?.operands.get(1),
                Some(Operand::ImmInt(16))
            ) {
                return None;
            }
        }
        if sync
            != [
                "cp.async.commit_group",
                "cp.async.wait_group",
                "bar.sync",
                "bar.sync",
            ]
            || tile.stores.len() != 16
            || tile.mma.len() != 40
        {
            return None;
        }
        if let Terminator::CondBranch { guard, .. } = &cfg.blocks[exit].term {
            let [test] = tile.defs.get(guard.pred_reg.as_str())?.as_slice() else {
                return None;
            };
            if !cfg.blocks[exit]
                .insts(&lowered.entry)
                .any(|i| i.site_id == test.site_id)
            {
                return None;
            }
            let cmp = lowered.sites.setp_cmps.get(&test.site_id)?;
            layout.goals.push(format!(
                "(= {} (and (= {} 0) (= (mod {} 4) 0)))",
                fmt_linear_cmp(cmp, ""),
                layout.warp,
                layout.lane
            ));
        }
        Some(tile)
    }

    fn single(&self, src: &Operand, use_at: &PtxInst, op: &str) -> Option<&'a PtxInst> {
        let [def] = self.defs.get(reg(src)?)?.as_slice() else {
            return None;
        };
        (def.site_id < use_at.site_id
            && def.full_mnemonic() == op
            && (def.opcode == "ldmatrix" || def.operands.first()? == src))
            .then_some(*def)
    }

    fn matrix(&self, mma: &PtxInst, op: &str) -> Option<&'a PtxInst> {
        let b = mma.operands.get(2)?;
        let Operand::Tuple(pair) = b else { return None };
        let [lo, hi] = pair.as_slice() else {
            return None;
        };
        let load = self.single(lo, mma, op)?;
        (load.operands.first()? == b && self.single(hi, mma, op)?.site_id == load.site_id)
            .then_some(load)
    }
}

fn zero(i: &PtxInst) -> bool {
    i.full_mnemonic() == "mov.f32" && matches!(i.operands.get(1), Some(Operand::ImmF32Bits(0)))
}

fn duplicated_pair(mma: &PtxInst) -> Option<[&Operand; 2]> {
    let [d, Operand::Tuple(a), _, c] = mma.operands.as_slice() else {
        return None;
    };
    let [lo, lo_dup, hi, hi_dup] = a.as_slice() else {
        return None;
    };
    (lo == lo_dup && hi == hi_dup && d == c).then_some([lo, hi])
}

fn dest(mma: &PtxInst, slot: usize) -> Option<&Operand> {
    let Operand::Tuple(d) = mma.operands.first()? else {
        return None;
    };
    if d.len() != 4 || d.iter().any(|r| d.iter().filter(|&s| r == s).count() != 1) {
        return None;
    }
    d.get(slot)
}

impl<'a> Tile<'a> {
    fn qk(&self, layout: &mut Layout<'_>, q: &str) -> Option<()> {
        for (i, &mma) in self.mma[..32].iter().enumerate() {
            let (step, half) = (i / 2, i % 2);
            layout.matrix(self.matrix(mma, KEY)?, step, Some(half))?;
            for (h, a) in duplicated_pair(mma)?.into_iter().enumerate() {
                let ld = self.single(a, mma, "ld.global.u32")?;
                let site = layout.lowered.sites.global_sites.get(&ld.site_id)?;
                if site.buf_name != q
                    || site.width_elems != 2
                    || site.width_bytes != 4
                    || !self.pre.contains(&ld.site_id)
                {
                    return None;
                }
                layout.goals.push(format!(
                    "(= {} (+ (* 256 {}) (* 2 (mod {} 4)) {}))",
                    fmt_linear_expr(site.linear_elem_offset.as_ref()?, ""),
                    layout.row,
                    layout.lane,
                    16 * step + 8 * h
                ));
            }
            for slot in 0..2 {
                let d = dest(mma, slot)?;
                let writes = self.defs.get(reg(d)?)?;
                if writes.len() != 17
                    || !zero(writes[0])
                    || !self.body.contains(&writes[0].site_id)
                    || writes[step + 1].site_id != mma.site_id
                    || d != dest(self.mma[half], slot)?
                {
                    return None;
                }
            }
        }
        Some(())
    }

    fn sentinel(&self, op: &Operand, use_at: &PtxInst) -> Option<()> {
        let src = if reg(op).is_some() {
            self.single(op, use_at, "mov.f32")?.operands.get(1)?
        } else {
            op
        };
        let Operand::ImmF32Bits(bits) = src else {
            return None;
        };
        (f32::from_bits(*bits) <= -1e20).then_some(())
    }

    fn score(&self, layout: &mut Layout<'_>, i: usize, mask: &PtxInst) -> Option<()> {
        let [_, a, b, p] = mask.operands.as_slice() else {
            return None;
        };
        let (score, pred, invert) = if self.sentinel(a, mask).is_some() {
            (b, self.single(p, mask, "setp.ge.u32")?, true)
        } else {
            self.sentinel(b, mask)?;
            (a, self.single(p, mask, "setp.lt.u32")?, false)
        };
        let scale = self.single(score, mask, "mul.f32")?;
        let [_, dot, Operand::ImmF32Bits(bits)] = scale.operands.as_slice() else {
            return None;
        };
        let last = self.mma[30 + i / 2];
        if *bits != (std::f32::consts::LOG2_E / 16.0).to_bits()
            || dot != dest(last, i % 2)?
            || scale.site_id <= last.site_id
            || !self.body.contains(&pred.site_id)
        {
            return None;
        }
        let cmp = layout.lowered.sites.setp_cmps.get(&pred.site_id)?;
        let test = fmt_linear_cmp(cmp, "");
        let active = if invert {
            format!("(not {test})")
        } else {
            test
        };
        layout.goals.push(format!(
            "(= {active} (< (+ {} (* 2 (mod {} 4)) {}) {}))",
            layout.iv,
            layout.lane,
            [0, 1, 8, 9][i],
            layout.len
        ));
        Some(())
    }

    /// Each bit represents one (relative lane, score) pair. A shuffle
    /// permutes the four nibbles. Reject duplicate contributions even to max.
    fn reduction(
        &self,
        src: &Operand,
        use_at: &PtxInst,
        leaves: &[&Operand],
        op: &str,
        depth: u8,
    ) -> Option<u16> {
        if let Some(i) = leaves.iter().position(|&r| r == src) {
            let [def] = self.defs.get(reg(src)?)?.as_slice() else {
                return None;
            };
            return (def.site_id < use_at.site_id).then_some(1 << i);
        }
        let next = depth.checked_sub(1)?;
        if let Some(shfl) = self.single(src, use_at, "shfl.sync.bfly.b32") {
            let [
                _,
                s,
                Operand::ImmInt(dist),
                Operand::ImmInt(31),
                Operand::ImmInt(0xffff_ffff),
            ] = shfl.operands.as_slice()
            else {
                return None;
            };
            let bits = self.reduction(s, shfl, leaves, op, next)?;
            return match dist {
                1 => Some(((bits & 0x0f0f) << 4) | ((bits & 0xf0f0) >> 4)),
                2 => Some(bits.rotate_left(8)),
                _ => None,
            };
        }
        let combine = self.single(src, use_at, op)?;
        let [_, a, b] = combine.operands.as_slice() else {
            return None;
        };
        let left = self.reduction(a, combine, leaves, op, next)?;
        let right = self.reduction(b, combine, leaves, op, next)?;
        (left & right == 0).then_some(left | right)
    }

    fn difference(
        &self,
        weight: &Operand,
        use_at: &PtxInst,
    ) -> Option<(&'a Operand, &'a Operand, &'a PtxInst)> {
        let exp = self
            .single(weight, use_at, "ex2.approx.f32")
            .or_else(|| self.single(weight, use_at, "ex2.approx.ftz.f32"))?;
        let sub = self.single(exp.operands.get(1)?, exp, "sub.f32")?;
        Some((sub.operands.get(1)?, sub.operands.get(2)?, sub))
    }

    fn softmax(
        &self,
        layout: &mut Layout<'_>,
        alpha: &Operand,
        denom: &Operand,
    ) -> Option<(&'a Operand, u32)> {
        let [init, update] = self.defs.get(reg(denom)?)?.as_slice() else {
            return None;
        };
        let [_, l, factor, sum] = update.operands.as_slice() else {
            return None;
        };
        if !self.pre.contains(&init.site_id)
            || !zero(init)
            || !self.body.contains(&update.site_id)
            || update.full_mnemonic() != "fma.rn.f32"
            || l != denom
            || factor != alpha
        {
            return None;
        }
        let (m, new, diff) = self.difference(alpha, update)?;
        let max = self.single(new, diff, "max.f32")?;
        let [_, old, tile] = max.operands.as_slice() else {
            return None;
        };
        let [init, commit] = self.defs.get(reg(m)?)?.as_slice() else {
            return None;
        };
        if !self.pre.contains(&init.site_id)
            || init.full_mnemonic() != "mov.f32"
            || old != m
            || !self.body.contains(&commit.site_id)
            || commit.full_mnemonic() != "mov.f32"
            || commit.operands.get(1)? != new
            || commit.site_id <= diff.site_id
        {
            return None;
        }
        self.sentinel(init.operands.get(1)?, init)?;
        let mut scores = Vec::new();
        let mut probs = Vec::new();
        let pv = self.mma[32];
        for packed in duplicated_pair(pv)? {
            let cvt = self.single(packed, pv, "cvt.rn.bf16x2.f32")?;
            let [_, hi, lo] = cvt.operands.as_slice() else {
                return None;
            };
            for p in [lo, hi] {
                let (s, m_new, sub) = self.difference(p, cvt)?;
                if m_new != new || sub.site_id <= max.site_id {
                    return None;
                }
                self.score(layout, scores.len(), self.single(s, sub, "selp.f32")?)?;
                scores.push(s);
                probs.push(p);
            }
        }
        if self.reduction(tile, max, &scores, "max.f32", 8)? != u16::MAX
            || self.reduction(sum, update, &probs, "add.f32", 8)? != u16::MAX
        {
            return None;
        }
        Some((m, self.single(tile, max, "max.f32")?.site_id))
    }

    fn output(&self, layout: &mut Layout<'_>, node: &TensorNode) -> Option<u32> {
        let TensorNode::Attention { out, out_lse, .. } = node else {
            return None;
        };
        let mut row = None;
        for (i, &pv) in self.mma[32..].iter().enumerate() {
            if duplicated_pair(pv)? != duplicated_pair(self.mma[32])? {
                return None;
            }
            layout.matrix(self.matrix(pv, VALUE)?, i, None)?;
            for slot in 0..2 {
                let acc = dest(pv, slot)?;
                let [init, scale, update] = self.defs.get(reg(acc)?)?.as_slice() else {
                    return None;
                };
                let [_, o, alpha] = scale.operands.as_slice() else {
                    return None;
                };
                if !zero(init)
                    || !self.pre.contains(&init.site_id)
                    || !self.body.contains(&scale.site_id)
                    || scale.full_mnemonic() != "mul.f32"
                    || o != acc
                    || update.site_id != pv.site_id
                {
                    return None;
                }
                let store = self.stores[2 * i + slot];
                let div = self.single(store.operands.get(1)?, store, "div.rn.f32")?;
                let [_, num, l] = div.operands.as_slice() else {
                    return None;
                };
                if num != acc || div.site_id <= pv.site_id || row.is_some_and(|r| r != (alpha, l)) {
                    return None;
                }
                self.difference(alpha, scale)?;
                row = Some((alpha, l));
                let site = layout.lowered.sites.global_sites.get(&store.site_id)?;
                if site.buf_name != *out || site.width_elems != 1 {
                    return None;
                }
                layout.goals.push(format!(
                    "(= {} (+ (* 256 {}) (* 64 {}) (* 2 (mod {} 4)) {}))",
                    fmt_linear_expr(site.linear_elem_offset.as_ref()?, ""),
                    layout.row,
                    layout.warp,
                    layout.lane,
                    8 * i + slot
                ));
            }
        }
        let (alpha, l) = row?;
        let (m, tile_max) = self.softmax(layout, alpha, l)?;
        if let Some(name) = out_lse {
            let store = self.lse?;
            let site = layout.lowered.sites.global_sites.get(&store.site_id)?;
            let mul = self.single(store.operands.get(1)?, store, "mul.f32")?;
            let [_, s, Operand::ImmF32Bits(bits)] = mul.operands.as_slice() else {
                return None;
            };
            let add = self.single(s, mul, "add.f32")?;
            let [_, a, b] = add.operands.as_slice() else {
                return None;
            };
            let log = self.single(b, add, "lg2.approx.f32")?;
            if site.buf_name != *name
                || *bits != std::f32::consts::LN_2.to_bits()
                || a != m
                || log.operands.get(1)? != l
                || log.site_id <= self.mma[39].site_id
            {
                return None;
            }
            layout.goals.push(format!(
                "(=> (and (= {} 0) (= (mod {} 4) 0)) (= {} {}))",
                layout.warp,
                layout.lane,
                fmt_linear_expr(site.linear_elem_offset.as_ref()?, ""),
                layout.row
            ));
        }
        Some(tile_max)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify(
    ctx: &LiftCtx<'_>,
    launch: &LaunchBinding,
    node: &TensorNode,
    meta: &LoopHeaderMeta,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> Option<u32> {
    let lowered = ctx.lowered;
    let line = lowered.cfg.blocks[meta.body_entry]
        .first_inst(&lowered.entry)
        .map_or(1, |i| lowered.origins.source_line(i.site_id));
    let diagnostic = |code: &str, message: &str| FailureDiagnostic {
        domain: Domain::Functional,
        code: code.into(),
        line,
        message: message.into(),
        witness: BTreeMap::new(),
    };
    let TensorNode::Attention { q, .. } = node else {
        return None;
    };
    let mut reject = |message| {
        failures.push(diagnostic("PagedMmaScheduleMismatch", message));
        None
    };
    let Some(mut layout) = Layout::new(ctx, launch, node, meta) else {
        return reject(
            "expected GQA-8 BF16 tensors, one length load, iv = 0..length by 16 and four paged K/V copies per warp",
        );
    };
    let Some(tile) = Tile::collect(&mut layout, node, meta) else {
        return reject("expected a straight-line MMA loop with K/V publication and reuse barriers");
    };
    if tile.qk(&mut layout, q).is_none() {
        return reject(
            "expected two complete 256-channel QK MMA chains with duplicated query rows",
        );
    }
    let Some(tile_max) = tile.output(&mut layout, node) else {
        return reject(
            "expected live scaled and masked QK scores, complete row max/sum, packed PV fragments and normalized output stores",
        );
    };
    let vars = &lowered.var_table;
    match check_checked_smt2_with_witness(
        &emit_var_preamble(vars, "QF_LIA", false),
        &format!("(assert (not (and {})))\n", layout.goals.join(" ")),
        vars,
        mode,
        timeout_ms,
    ) {
        SmtResult::Proved => return Some(tile_max),
        SmtResult::Refuted { witness, .. } => failures.push(FailureDiagnostic {
            witness,
            ..diagnostic(
                "PagedMmaLayoutMismatch",
                "paged GQA-8 tensor, page table, SMEM fragment address or live score mask differs from its logical coordinate",
            )
        }),
        other => inconclusives.push(diagnostic(
            "PagedMmaLayoutInconclusive",
            &format!("could not prove paged MMA layout: {other:?}"),
        )),
    }
    None
}
