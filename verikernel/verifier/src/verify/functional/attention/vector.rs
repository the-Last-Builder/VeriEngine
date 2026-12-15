//! Packed paged decode: one warp owns one query head and each lane owns eight
//! adjacent channels. Prove the layout before abstracting a full warp dot to `s`.

use super::super::expr::{
    BinaryMathOp, ScalarConst, TensorExpr, UnaryMathOp, expr_add, expr_binary, expr_mul, expr_sub,
    expr_unary,
};
use super::super::lift::LiftCtx;
use super::{discharge_online_softmax_ufnra, eval_loop_body_sym, expr_to_ufnra_smt};
use crate::ptx::{
    CanonicalLoopShape, LoopHeaderMeta, LoweredKernel, Operand, PtxInst, Terminator, VarTable,
};
use crate::smt::{
    SmtResult, SolverMode, check_checked_smt2_with_witness, emit_var_preamble, fmt_linear_cmp,
    fmt_linear_expr,
};
use crate::spec::{
    BufferAccess, DimBound, LaunchBinding, OpSpec, ParamSpec, ShapeDimExpr, SpecDType, TensorNode,
    ValueRange, dim_exprs_equivalent,
};
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

pub(super) fn reg(op: &Operand) -> Option<&str> {
    match op {
        Operand::Reg(r) => Some(r),
        _ => None,
    }
}

pub(super) fn buffer<'a>(
    spec: &'a OpSpec,
    name: &str,
    dtype: SpecDType,
    access: BufferAccess,
) -> Option<(&'a [String], Option<ValueRange>)> {
    let ParamSpec::Buffer {
        shape,
        dtype: dt,
        access: mode,
        value_range,
        ..
    } = spec.params.iter().find(|p| p.name() == name)?
    else {
        return None;
    };
    (dtype == *dt && access == *mode).then_some((shape, *value_range))
}

pub(super) fn dim_expr_to_smt(
    expr: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
    vars: &VarTable,
) -> Option<String> {
    match expr {
        ShapeDimExpr::Const(v) => Some(v.to_string()),
        ShapeDimExpr::Sym(sym) => {
            if let Some(eq_v) = dims.get(sym).and_then(|b| b.eq) {
                Some(eq_v.to_string())
            } else {
                Some(format!("v_{}", vars.id_of(sym)?))
            }
        }
        ShapeDimExpr::DivConst { sym, divisor } if *divisor > 0 => {
            let base = dim_expr_to_smt(&ShapeDimExpr::Sym(sym.clone()), dims, vars)?;
            Some(format!("(div {base} {divisor})"))
        }
        ShapeDimExpr::CeilDiv(inner, divisor) if *divisor > 0 => {
            let base = dim_expr_to_smt(inner, dims, vars)?;
            Some(format!("(div (+ {base} {}) {divisor})", divisor - 1))
        }
        ShapeDimExpr::Mul(lhs, rhs) => {
            let l = dim_expr_to_smt(lhs, dims, vars)?;
            let r = dim_expr_to_smt(rhs, dims, vars)?;
            Some(format!("(* {l} {r})"))
        }
        ShapeDimExpr::Add(terms) if !terms.is_empty() => {
            let mut parts = Vec::with_capacity(terms.len());
            for t in terms {
                parts.push(dim_expr_to_smt(t, dims, vars)?);
            }
            if parts.len() == 1 {
                parts.into_iter().next()
            } else {
                Some(format!("(+ {})", parts.join(" ")))
            }
        }
        _ => None,
    }
}

/// One implication per actual memory access or control-flow edge. The solver
/// preamble includes the IV stride, div/mod, min-clamp and integer load domains.
struct Layout<'a> {
    lowered: &'a LoweredKernel,
    goals: Vec<String>,
    iv: String,
    len: String,
    page: String,
    count_bound: Option<String>,
    warp: String,
    lane: String,
    query_row: String,
    kv_base: String,
    steps: usize,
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
            page_table: Some(table),
            kv_lens: Some(lens),
            causal: false,
            swa_window: None,
            score_softcap: None,
            out_lse,
            ..
        } = node
        else {
            return None;
        };
        let (query, _) = buffer(ctx.spec, q, SpecDType::Bf16, BufferAccess::In)?;
        let (keys, _) = buffer(ctx.spec, k, SpecDType::Bf16, BufferAccess::In)?;
        let (values, _) = buffer(ctx.spec, v, SpecDType::Bf16, BufferAccess::In)?;
        let (output, _) = buffer(ctx.spec, out, SpecDType::F32, BufferAccess::Out)?;
        let (pages, page_range) = buffer(ctx.spec, table, SpecDType::U32, BufferAccess::In)?;
        let (lengths, len_range) = buffer(ctx.spec, lens, SpecDType::U32, BufferAccess::In)?;
        let [batch, hq, sq, d] = query else {
            return None;
        };
        let [count, size, hkv, dk] = keys else {
            return None;
        };
        let [b, capacity] = pages else { return None };
        if let Some(name) = out_lse {
            let (lse, _) = buffer(ctx.spec, name, SpecDType::F32, BufferAccess::Out)?;
            if lse != &query[..3] {
                return None;
            }
        }
        // The split is part of the logical batch, not an independent copy of it.
        let splits = launch.grid[2].parse::<u32>().ok()?;
        let grid_batch = ShapeDimExpr::Mul(
            Box::new(ShapeDimExpr::Const(u64::from(splits))),
            Box::new(ShapeDimExpr::parse(&launch.grid[1]).ok()?),
        );
        let page_size = size.parse::<u32>().ok()?;
        let heads = hkv.parse::<u32>().ok()?;
        let warps = launch.block[0] / 32;
        let len_range = len_range?;
        let static_count = count.parse::<u32>().ok();
        if let Some(static_n) = static_count {
            let page_range = page_range?;
            if page_range.min < 0.0 || page_range.max >= f64::from(static_n) {
                return None;
            }
        } else if let Some(page_range) = page_range
            && (page_range.min < 0.0 || page_range.max > f64::from(u32::MAX))
        {
            return None;
        }
        if keys != values
            || query != output
            || sq != "1"
            || d != "256"
            || d != dk
            || b != batch
            || lengths != std::slice::from_ref(batch)
            || heads == 0
            || warps == 0
            || page_size == 0
            || launch.block != [32 * warps, 1, 1]
            || &launch.grid[0] != hkv
            || splits == 0
            || !dim_exprs_equivalent(
                &ShapeDimExpr::parse(batch).ok()?,
                &grid_batch,
                &ctx.spec.dims,
            )
            || hq.parse::<u32>().ok()? != heads.checked_mul(warps)?
            || len_range.min < 1.0
            || len_range.max > f64::from(capacity.parse::<u32>().ok()?.checked_mul(page_size)?)
        {
            return None;
        }
        let lowered = ctx.lowered;
        let vars = &lowered.var_table;
        let mut goals = Vec::new();
        let count_bound = if static_count.is_none() {
            let count_expr = ShapeDimExpr::parse(count).ok()?;
            let count_smt = dim_expr_to_smt(&count_expr, &ctx.spec.dims, vars)?;
            goals.push(format!("(>= {count_smt} 1)"));
            Some(count_smt)
        } else {
            None
        };
        let coord = |name| Some(format!("v_{}", vars.id_of(name)?));
        let (x, y, warp, lane) = (
            coord("ctaid.x")?,
            coord("ctaid.y")?,
            coord("warpid")?,
            coord("laneid")?,
        );
        let batch_index = if splits == 1 {
            y
        } else {
            format!("(+ (* {y} {splits}) {})", coord("ctaid.z")?)
        };
        let mut ivs = meta.induction_vars.values();
        let (init, stride, id) = ivs.next()?;
        let steps = usize::try_from(*stride).ok()?;
        if ivs.next().is_some()
            || !init.terms.is_empty()
            || init.constant != 0
            || !(steps == 1 || (steps == 4 && warps == 8 && page_size == 4))
            || len_range.max > f64::from(u32::MAX - steps as u32)
        {
            return None;
        }
        let iv = format!("v_{id}");
        let mut read = |buf: &str, expected: &[String]| {
            let mut origins = vars.all().iter().filter_map(|var| {
                let origin = var.array_read.as_ref()?;
                (lowered.buffer_names.get(&origin.src_buf_id)? == buf)
                    .then_some((var.id, &origin.coords))
            });
            let (id, coords) = origins.next()?;
            if origins.next().is_some() || coords.len() != expected.len() {
                return None;
            }
            for (actual, want) in coords.iter().zip(expected) {
                goals.push(format!("(= {} {want})", fmt_linear_expr(actual, "")));
            }
            Some(format!("v_{id}"))
        };
        let len = read(lens, std::slice::from_ref(&batch_index))?;
        let page = read(
            table,
            &[batch_index.clone(), format!("(div {iv} {page_size})")],
        )?;
        // Compare the header structurally: an implication restricted to the
        // in-loop IV range alone cannot establish where the loop stops.
        let cond = meta.cond.as_ref()?;
        if cond.op != CmpOp::Lt
            || fmt_linear_expr(&cond.lhs, "") != iv
            || fmt_linear_expr(&cond.rhs, "") != len
        {
            return None;
        }
        let query_row = format!("(+ (* {batch_index} {hq}) (* {x} {warps}) {warp})");
        let pos = if steps == 1 {
            iv.clone()
        } else {
            format!("(+ {iv} (mod {warp} {steps}))")
        };
        let kv_base = format!(
            "(+ (* 256 (+ (* {heads} (+ (* {page} {page_size}) (mod {pos} {page_size}))) {x})) (* 8 {lane}))"
        );
        Some(Self {
            lowered,
            goals,
            iv,
            len,
            page,
            count_bound,
            warp,
            lane,
            query_row,
            kv_base,
            steps,
        })
    }

    fn check_global(
        &mut self,
        inst: &PtxInst,
        name: &str,
        output: Option<usize>,
        kv: bool,
    ) -> Option<()> {
        let site = self.lowered.sites.global_sites.get(&inst.site_id)?;
        if site.buf_name != name
            || site.is_store != output.is_some()
            || site.width_bytes != 16
            || site.width_elems != if output.is_some() { 4 } else { 8 }
        {
            return None;
        }
        let actual = fmt_linear_expr(site.linear_elem_offset.as_ref()?, "");
        if kv {
            // Tail producers may clamp to the final row, but no inactive rank
            // may be consumed. The per-rank branch is checked independently.
            // When K/V outer page capacity is symbolic, functional equivalence
            // holds over all valid in-bounds page indices (`page < count`), while
            // the memory domain independently proves unconditional safety (e.g.
            // via `min.u32(page, count - 1)`).
            if let Some(count_smt) = &self.count_bound {
                self.goals.push(format!(
                    "(=> (and (< (+ {} (mod {} {})) {}) (< {} {count_smt})) (= {actual} {}))",
                    self.iv, self.warp, self.steps, self.len, self.page, self.kv_base
                ));
            } else {
                self.goals.push(format!(
                    "(=> (< (+ {} (mod {} {})) {}) (= {actual} {}))",
                    self.iv, self.warp, self.steps, self.len, self.kv_base
                ));
            }
        } else {
            self.goals.push(format!(
                "(= {actual} (+ (* 256 {}) (* 8 {}) {}))",
                self.query_row,
                self.lane,
                output.unwrap_or(0)
            ));
        }
        Some(())
    }

    fn shared(&mut self, inst: &PtxInst, row: &str, word: usize) -> Option<()> {
        let site = self.lowered.sites.shared_sites.get(&inst.site_id)?;
        if site.width_bytes != 4
            || site.swizzle.is_some()
            || site.dest_rank.is_some()
            || site.is_cluster_async
        {
            return None;
        }
        // Exactly one producer for each (row, word, lane), with disjoint
        // 128-byte planes. Both sides must address the same physical tile.
        self.goals.push(format!(
            "(= {} (+ (* 512 {row}) {} (* 4 {})))",
            fmt_linear_expr(&site.byte_offset, ""),
            128 * word,
            self.lane
        ));
        Some(())
    }

    fn branch(&mut self, bb: usize, expected: &str) -> Option<(usize, usize)> {
        let Terminator::CondBranch {
            guard,
            target,
            fallthrough,
            ..
        } = &self.lowered.cfg.blocks[bb].term
        else {
            return None;
        };
        let mut defs = self.lowered.cfg.dom[bb]
            .iter()
            .flat_map(|&b| self.lowered.cfg.blocks[b].insts(&self.lowered.entry))
            .filter(
                |i| matches!(i.operands.first(), Some(Operand::Reg(r)) if *r == guard.pred_reg),
            );
        let test = defs.next()?;
        if defs.next().is_some() || !guard.negated {
            return None;
        }
        let cmp = self.lowered.sites.setp_cmps.get(&test.site_id)?;
        self.goals
            .push(format!("(= {} {expected})", fmt_linear_cmp(cmp, "")));
        Some((*fallthrough, *target))
    }
}

fn next(lowered: &LoweredKernel, bb: usize) -> Option<usize> {
    let [succ] = *lowered.cfg.blocks[bb].successors().as_slice() else {
        return None;
    };
    Some(succ)
}

struct Schedule<'a> {
    pre: Vec<&'a PtxInst>,
    producers: Vec<Vec<&'a PtxInst>>,
    rows: Vec<Vec<&'a PtxInst>>,
    post: Vec<&'a PtxInst>,
    lse: Vec<&'a PtxInst>,
}

impl<'a> Schedule<'a> {
    fn collect(layout: &mut Layout<'a>, meta: &LoopHeaderMeta, has_lse: bool) -> Option<Self> {
        let lowered = layout.lowered;
        let cfg = &lowered.cfg;
        let hdr = meta.header_bb;
        let body = meta.body_entry;
        let all = |bb: usize| cfg.blocks[bb].insts(&lowered.entry).collect::<Vec<_>>();
        if cfg.loops.len() != 1
            || next(lowered, 0)? != hdr
            || !matches!(
                cfg.loop_shapes.get(&hdr),
                Some(CanonicalLoopShape::PreTested { .. })
            )
            || layout.branch(hdr, &format!("(< {} {})", layout.iv, layout.len))?
                != (body, meta.exit_bb)
        {
            return None;
        }
        let lse = if has_lse {
            let (writer, join) = layout.branch(meta.exit_bb, &format!("(= {} 0)", layout.lane))?;
            if next(lowered, writer)? != join
                || !matches!(cfg.blocks[join].term, Terminator::Ret)
                || all(join).iter().any(|i| i.opcode != "ret")
            {
                return None;
            }
            all(writer)
        } else {
            if !matches!(cfg.blocks[meta.exit_bb].term, Terminator::Ret) {
                return None;
            }
            vec![]
        };
        let mut producers = vec![];
        let mut rows = vec![];
        let mut controls = all(hdr);
        let mut publish_block = None;
        let mut latch = body;
        let shared = !lowered.sites.shared_sites.is_empty();
        if shared {
            let (key, other) =
                layout.branch(body, &format!("(< {} {})", layout.warp, layout.steps))?;
            controls.extend(all(body));
            producers.push(all(key));
            latch = next(lowered, key)?;
            publish_block = Some(latch);
            if layout.steps == 1 {
                if other != latch {
                    return None;
                }
            } else {
                if next(lowered, other)? != latch || key == other {
                    return None;
                }
                producers.push(all(other));
            }
        }
        if layout.steps == 1 {
            rows.push(all(latch));
        } else {
            if !shared {
                return None;
            }
            for rank in 0..layout.steps {
                let (row, join) = layout.branch(
                    latch,
                    &format!("(< (+ {} {rank}) {})", layout.iv, layout.len),
                )?;
                if next(lowered, row)? != join || row == join {
                    return None;
                }
                controls.extend(all(latch));
                rows.push(all(row));
                latch = join;
            }
            controls.extend(all(latch));
        }
        if next(lowered, latch)? != hdr {
            return None;
        }
        let mut regions = lowered.sites.shared_sites.values().map(|s| s.region_id);
        if let Some(first) = regions.next()
            && regions.any(|r| r != first)
        {
            return None;
        }
        let mut barriers = vec![];
        let iv_reg = meta.induction_vars.keys().next()?;
        let mut defs = BTreeMap::new();
        for (bb, block) in cfg.blocks.iter().enumerate() {
            for inst in block.insts(&lowered.entry) {
                if inst.guard.is_some() {
                    return None;
                }
                if inst.opcode == "bar" {
                    if inst.full_mnemonic() != "bar.sync"
                        || !matches!(inst.operands.as_slice(), [Operand::ImmInt(0..=15)])
                    {
                        return None;
                    }
                    barriers.push((bb, inst.site_id));
                }
                if !matches!(inst.opcode.as_str(), "st" | "bar" | "ret") {
                    inst.operands.first()?.for_each_defined_reg(|dst| {
                        defs.entry(dst).or_insert_with(Vec::new).push((bb, inst));
                    });
                }
            }
        }
        for (dst, writes) in defs {
            if writes.len() == 1 || writes.iter().all(|(_, i)| i.opcode == "shfl") {
                continue;
            }
            if dst == iv_reg && writes.len() == 2 && writes[1].0 == latch {
                continue;
            }
            if writes.len() != layout.steps + 1
                || writes[0].0 != 0
                || writes[0].1.full_mnemonic() != "mov.f32"
                || !rows.iter().zip(&writes[1..]).all(|(row, (_, inst))| {
                    row.iter().any(|i| i.site_id == inst.site_id)
                        && matches!(inst.full_mnemonic().as_str(), "mov.f32" | "fma.rn.f32")
                })
            {
                return None;
            }
        }
        if shared {
            let [(publish, before), (reuse, after)] = *barriers.as_slice() else {
                return None;
            };
            if Some(publish) != publish_block || reuse != latch {
                return None;
            }
            for row in &rows {
                if row
                    .iter()
                    .any(|i| i.has_modifier("shared") && !(before < i.site_id && i.site_id < after))
                {
                    return None;
                }
            }
        } else if !barriers.is_empty() {
            return None;
        }
        if controls
            .iter()
            .any(|inst| !is_index(inst) && inst.opcode != "bar")
        {
            return None;
        }
        Some(Self {
            pre: all(0),
            producers,
            rows,
            post: all(meta.exit_bb),
            lse,
        })
    }
}

pub(super) fn is_index(inst: &PtxInst) -> bool {
    matches!(
        inst.full_mnemonic().as_str(),
        "ld.param.u64"
            | "ld.param.u32"
            | "mov.u32"
            | "mad.lo.u32"
            | "mad.wide.u32"
            | "mul.lo.u32"
            | "mul.wide.u32"
            | "add.u64"
            | "add.u32"
            | "sub.u32"
            | "shr.u32"
            | "and.b32"
            | "sub.s32"
            | "min.u32"
            | "ld.global.u32"
            | "setp.lt.u32"
            | "setp.eq.u32"
    )
}

/// Typed provenance is local to one row. The four b32s are not four scalar
/// BF16 loads; each must be split low-half first, then converted to f32.
#[derive(Default, Clone)]
struct Elements<'a> {
    words: BTreeMap<&'a str, (&'a str, usize)>,
    halves: BTreeMap<&'a str, (&'a str, usize)>,
    floats: BTreeMap<&'a str, (&'a str, usize)>,
}

impl<'a> Elements<'a> {
    fn load(
        &mut self,
        layout: &mut Layout<'_>,
        inst: &'a PtxInst,
        name: &'a str,
        kv: bool,
    ) -> Option<()> {
        layout.check_global(inst, name, None, kv)?;
        let [Operand::Tuple(words), _] = inst.operands.as_slice() else {
            return None;
        };
        if inst.full_mnemonic() != "ld.global.v4.b32" || words.len() != 4 {
            return None;
        }
        for (word, dst) in words.iter().enumerate() {
            self.words.insert(reg(dst)?, (name, word));
        }
        Some(())
    }

    fn unpack(&mut self, inst: &'a PtxInst) -> Option<()> {
        match inst.operands.as_slice() {
            [Operand::Tuple(pair), src] if inst.full_mnemonic() == "mov.b32" && pair.len() == 2 => {
                let &(name, word) = self.words.get(reg(src)?)?;
                for (half, dst) in pair.iter().enumerate() {
                    self.halves.insert(reg(dst)?, (name, 2 * word + half));
                }
            }
            [dst, src] if inst.full_mnemonic() == "cvt.f32.bf16" => {
                self.floats.insert(reg(dst)?, *self.halves.get(reg(src)?)?);
            }
            _ => return None,
        }
        Some(())
    }
}

fn producers<'a>(
    layout: &mut Layout<'_>,
    blocks: &[Vec<&'a PtxInst>],
    k: &'a str,
    v: &'a str,
) -> Option<()> {
    let mut planes = BTreeSet::new();
    for (i, block) in blocks.iter().enumerate() {
        let mut elements = Elements::default();
        for &inst in block {
            if is_index(inst) {
                continue;
            }
            match inst.full_mnemonic().as_str() {
                "ld.global.v4.b32" => {
                    let name = layout
                        .lowered
                        .sites
                        .global_sites
                        .get(&inst.site_id)?
                        .buf_name
                        .as_str();
                    if name != k && name != v || blocks.len() == 2 && name != [k, v][i] {
                        return None;
                    }
                    elements.load(layout, inst, if name == k { k } else { v }, true)?;
                }
                "st.shared.u32" => {
                    let &(name, word) = elements.words.get(reg(inst.operands.get(1)?)?)?;
                    if !planes.insert((name, word)) {
                        return None;
                    }
                    let row = if blocks.len() == 2 {
                        layout.warp.clone()
                    } else {
                        usize::from(name == v).to_string()
                    };
                    layout.shared(inst, &row, word)?;
                }
                _ => return None,
            }
        }
    }
    (planes.len() == 8).then_some(())
}

/// The normalized stores determine the persistent denominator and the exact
/// correspondence between every output accumulator and its V component.
struct Accumulators<'a> {
    m: &'a str,
    l: &'a str,
    o: Vec<&'a str>,
}

fn accumulators<'a>(
    layout: &mut Layout<'_>,
    schedule: &Schedule<'a>,
    out: &str,
) -> Option<Accumulators<'a>> {
    let max = schedule.rows.first()?.iter().find(|i| i.opcode == "max")?;
    let m = reg(max.operands.get(1)?)?;
    let mut quotients = BTreeMap::new();
    let mut l = None;
    let mut o = vec![];
    for &inst in &schedule.post {
        if is_index(inst) || inst.opcode == "ret" {
            continue;
        }
        match inst.operands.as_slice() {
            [dst, a, b] if inst.full_mnemonic() == "div.rn.f32" => {
                quotients.insert(reg(dst)?, (reg(a)?, reg(b)?));
            }
            [_, Operand::Tuple(items)]
                if inst.full_mnemonic() == "st.global.v4.f32" && items.len() == 4 =>
            {
                layout.check_global(inst, out, Some(o.len()), false)?;
                for item in items {
                    let &(num, den) = quotients.get(reg(item)?)?;
                    if l.replace(den).is_some_and(|prev| prev != den) {
                        return None;
                    }
                    o.push(num);
                }
            }
            _ => return None,
        }
    }
    let l = l?;
    if o.len() != 8
        || o.iter()
            .copied()
            .chain([m, l])
            .collect::<BTreeSet<_>>()
            .len()
            != 10
    {
        return None;
    }
    Some(Accumulators { m, l, o })
}

/// The live maximum is in base two: ln(sum(exp(score))) = (m + lg2(l)) * ln(2).
/// Accept the distributed product too, but never a log or maximum from a temporary row.
fn check_lse(
    layout: &mut Layout<'_>,
    insts: &[&PtxInst],
    name: &str,
    acc: &Accumulators<'_>,
) -> Option<()> {
    let m = sym("m_final");
    let log_l = expr_unary(UnaryMathOp::Log2, sym("l_final"));
    let natural = |x| expr_mul(x, TensorExpr::Const(ScalarConst::from_f32(super::LN_2_F32)));
    let base_two = expr_add(m.clone(), log_l.clone());
    let m_ln2 = natural(m.clone());
    let ln_l = natural(log_l.clone());
    let expected = [
        natural(base_two.clone()),
        expr_add(m_ln2.clone(), ln_l.clone()),
    ];
    let intermediates = [base_two, m_ln2, ln_l];
    let mut regs = BTreeMap::from([(acc.m.to_owned(), m)]);
    let mut store = None;
    for &inst in insts {
        if is_index(inst) {
            continue;
        }
        match (inst.full_mnemonic().as_str(), inst.operands.as_slice()) {
            ("lg2.approx.f32", [dst, src]) if reg(src)? == acc.l => {
                regs.insert(reg(dst)?.to_owned(), log_l.clone());
            }
            ("add.f32" | "mul.f32" | "fma.rn.f32", [dst, ..]) => {
                eval_loop_body_sym(inst, &mut regs, layout.lowered, "");
                let expr = regs.get(reg(dst)?)?;
                if !intermediates.contains(expr) && !expected.contains(expr) {
                    return None;
                }
            }
            ("st.global.f32", [_, src]) if store.is_none() => {
                let site = layout.lowered.sites.global_sites.get(&inst.site_id)?;
                if !site.is_store
                    || site.buf_name != name
                    || site.width_bytes != 4
                    || site.width_elems != 1
                    || !expected.contains(regs.get(reg(src)?)?)
                {
                    return None;
                }
                store = Some(fmt_linear_expr(site.linear_elem_offset.as_ref()?, ""));
            }
            _ => return None,
        }
    }
    layout.goals.push(format!(
        "(=> (= {} 0) (= {} {}))",
        layout.lane, store?, layout.query_row
    ));
    Some(())
}

fn query<'a>(
    layout: &mut Layout<'_>,
    pre: &[&'a PtxInst],
    acc: &Accumulators<'_>,
    q: &'a str,
) -> Option<Elements<'a>> {
    let mut elements = Elements::default();
    let mut initial = BTreeMap::new();
    for &inst in pre {
        if is_index(inst) {
            continue;
        }
        match inst.full_mnemonic().as_str() {
            "ld.global.v4.b32" => elements.load(layout, inst, q, false)?,
            "mov.f32" => {
                let [dst, Operand::ImmF32Bits(bits)] = inst.operands.as_slice() else {
                    return None;
                };
                initial.insert(reg(dst)?, f32::from_bits(*bits));
            }
            _ => elements.unpack(inst)?,
        }
    }
    if !initial.get(acc.m)?.is_finite()
        || acc
            .o
            .iter()
            .chain([&acc.l])
            .any(|r| initial.get(r) != Some(&0.0))
    {
        return None;
    }
    Some(elements)
}

/// Track a subset of the eight paired products, then a subset of the five
/// independent XOR bits. A repeated shuffle distance or product is not a sum.
#[derive(Default)]
struct Dot<'a> {
    partial: BTreeMap<&'a str, (u8, u8)>,
    peers: BTreeMap<&'a str, (&'a str, u8)>,
}

impl<'a> Dot<'a> {
    fn eval(&mut self, inst: &'a PtxInst, elems: &Elements<'_>, q: &str, k: &str) -> Option<()> {
        let dst = reg(inst.operands.first()?)?;
        match inst.operands.as_slice() {
            [_, Operand::ImmF32Bits(0)] if inst.full_mnemonic() == "mov.f32" => {
                self.partial.insert(dst, (0, 0));
            }
            [_, a, b, c] if inst.full_mnemonic() == "fma.rn.f32" => {
                let &(qa, chan) = elems.floats.get(reg(a)?)?;
                let &(mask, 0) = self.partial.get(reg(c)?)? else {
                    return None;
                };
                if qa != q || elems.floats.get(reg(b)?)? != &(k, chan) || mask & (1 << chan) != 0 {
                    return None;
                }
                self.partial.insert(dst, (mask | (1 << chan), 0));
            }
            [
                _,
                src,
                Operand::ImmInt(d),
                Operand::ImmInt(31),
                Operand::ImmInt(0xffff_ffff),
            ] if inst.full_mnemonic() == "shfl.sync.bfly.b32"
                && matches!(d, 1 | 2 | 4 | 8 | 16) =>
            {
                let src = reg(src)?;
                // The source must already be live at the shuffle, not just at
                // the subsequent add. Only the peer temporary can be reused.
                self.partial.get(src)?;
                self.peers.insert(dst, (src, *d as u8));
            }
            [_, a, b] if inst.full_mnemonic() == "add.f32" => {
                let &(src, bit) = self.peers.get(reg(b)?)?;
                let &(u8::MAX, mask) = self.partial.get(src)? else {
                    return None;
                };
                if src != reg(a)? || mask & bit != 0 {
                    return None;
                }
                self.partial.insert(dst, (u8::MAX, mask | bit));
            }
            _ => return None,
        }
        Some(())
    }
}

fn sym(s: &str) -> TensorExpr {
    TensorExpr::ScalarParam(s.into())
}

type Recurrence = (String, String, String);

fn lift_recurrence(
    insts: &[&PtxInst],
    acc: &Accumulators<'_>,
    score: &str,
    elems: &Elements<'_>,
    v: &str,
    lowered: &LoweredKernel,
) -> Option<Recurrence> {
    let mut regs = BTreeMap::from([
        (acc.m.to_owned(), sym("m_old")),
        (acc.l.to_owned(), sym("l_old")),
        (score.to_owned(), sym("s")),
    ]);
    let old = |j| {
        if j == 0 {
            sym("o_old")
        } else {
            sym(&format!("o{j}"))
        }
    };
    let value = |j| {
        if j == 0 {
            sym("v")
        } else {
            sym(&format!("v{j}"))
        }
    };
    for (j, &o) in acc.o.iter().enumerate() {
        regs.insert(o.into(), old(j));
    }
    for (&r, &(src, j)) in &elems.floats {
        if src == v {
            regs.insert(r.into(), value(j));
        }
    }
    let m = expr_binary(BinaryMathOp::Max, sym("m_old"), sym("s"));
    let weight = |x| expr_unary(UnaryMathOp::Exp2, expr_sub(sym(x), m.clone()));
    let alpha = weight("m_old");
    let p = weight("s");
    let l = expr_add(expr_mul(sym("l_old"), alpha.clone()), p.clone());
    let output = |j| {
        expr_add(
            expr_mul(old(j), alpha.clone()),
            expr_mul(p.clone(), value(j)),
        )
    };
    // Only these subexpressions belong to a step. This also bounds the size
    // of the symbolic trees even for malformed exponential use-def graphs.
    let mut allowed = vec![
        m.clone(),
        l.clone(),
        alpha.clone(),
        p.clone(),
        expr_sub(sym("m_old"), m.clone()),
        expr_sub(sym("s"), m.clone()),
    ];
    for j in 0..8 {
        allowed.push(expr_mul(p.clone(), value(j)));
        allowed.push(output(j));
    }
    for &inst in insts {
        if is_index(inst) || inst.opcode == "bar" {
            continue;
        }
        if !matches!(
            inst.full_mnemonic().as_str(),
            "max.f32" | "sub.f32" | "ex2.approx.f32" | "mul.f32" | "fma.rn.f32" | "mov.f32"
        ) {
            return None;
        }
        let dst = reg(inst.operands.first()?)?;
        eval_loop_body_sym(inst, &mut regs, lowered, "");
        if !allowed.contains(regs.get(dst)?) {
            return None;
        }
    }
    if regs.get(acc.m)? != &m || regs.get(acc.l)? != &l {
        return None;
    }
    for (j, &o) in acc.o.iter().enumerate() {
        if regs.get(o)? != &output(j) {
            return None;
        }
    }
    // Every component has the same lifted expression modulo renaming. Prove
    // the resulting universally quantified one-component recurrence once.
    Some((
        expr_to_ufnra_smt(regs.get(acc.m)?)?,
        expr_to_ufnra_smt(regs.get(acc.l)?)?,
        expr_to_ufnra_smt(regs.get(acc.o[0])?)?,
    ))
}

fn lift(layout: &mut Layout<'_>, node: &TensorNode, meta: &LoopHeaderMeta) -> Option<Recurrence> {
    let TensorNode::Attention {
        q,
        k,
        v,
        out,
        scale,
        out_lse,
        ..
    } = node
    else {
        return None;
    };
    let schedule = Schedule::collect(layout, meta, out_lse.is_some())?;
    let acc = accumulators(layout, &schedule, out)?;
    if let Some(name) = out_lse {
        check_lse(layout, &schedule.lse, name, &acc)?;
    }
    let query = query(layout, &schedule.pre, &acc, q)?;
    let shared = !schedule.producers.is_empty();
    if shared {
        producers(layout, &schedule.producers, k, v)?;
    }
    let mut recurrence = None;
    for (rank, row) in schedule.rows.iter().enumerate() {
        let mut elems = query.clone();
        let mut dot = Dot::default();
        let mut reads = 0;
        let mut score = None;
        let start = row.iter().position(|i| i.opcode == "max")?;
        for &inst in &row[..start] {
            if is_index(inst) || inst.opcode == "bar" {
                continue;
            }
            match inst.full_mnemonic().as_str() {
                "ld.global.v4.b32" if !shared => {
                    let name = &layout
                        .lowered
                        .sites
                        .global_sites
                        .get(&inst.site_id)?
                        .buf_name;
                    if name != k && name != v {
                        return None;
                    }
                    elems.load(layout, inst, if name == k { k } else { v }, true)?;
                }
                "ld.shared.u32" if shared => {
                    let slot = rank + (reads / 4) * layout.steps;
                    layout.shared(inst, &slot.to_string(), reads % 4)?;
                    elems.words.insert(
                        reg(inst.operands.first()?)?,
                        (if reads < 4 { k } else { v }, reads % 4),
                    );
                    reads += 1;
                }
                "mov.b32" | "cvt.f32.bf16" => elems.unpack(inst)?,
                "mul.f32" => {
                    let [dst, src, Operand::ImmF32Bits(bits)] = inst.operands.as_slice() else {
                        return None;
                    };
                    if dot.partial.get(reg(src)?)? != &(u8::MAX, 31)
                        || *bits != ((*scale * std::f64::consts::LOG2_E) as f32).to_bits()
                    {
                        return None;
                    }
                    score = Some(reg(dst)?);
                }
                _ => dot.eval(inst, &elems, q, k)?,
            }
        }
        if shared && reads != 8 {
            return None;
        }
        let proof = lift_recurrence(&row[start..], &acc, score?, &elems, v, layout.lowered)?;
        if recurrence.as_ref().is_some_and(|prev| prev != &proof) {
            return None;
        }
        recurrence = Some(proof);
    }
    recurrence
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
) -> bool {
    let lowered = ctx.lowered;
    let line = lowered
        .cfg
        .blocks
        .iter()
        .flat_map(|b| b.insts(&lowered.entry))
        .find(|i| i.opcode == "max")
        .map_or(1, |i| lowered.origins.source_line(i.site_id));
    let diagnostic = |code: &str, message: &str| FailureDiagnostic {
        domain: Domain::Functional,
        code: code.into(),
        line,
        message: message.into(),
        witness: BTreeMap::new(),
    };
    let Some((layout, (m, l, o))) = Layout::new(ctx, launch, node, meta).and_then(|mut layout| {
        let recurrence = lift(&mut layout, node, meta)?;
        Some((layout, recurrence))
    }) else {
        inconclusives.push(diagnostic(
            "PackedAttentionInconclusive",
            "could not prove packed BF16 attention layout, full scaled warp dot, synchronized K/V provenance, normalized outputs or requested lane-zero LSE",
        ));
        return false;
    };
    let vars = &lowered.var_table;
    match check_checked_smt2_with_witness(
        &emit_var_preamble(vars, "QF_LIA", false),
        &format!("(assert (not (and {})))\n", layout.goals.join(" ")),
        vars,
        mode,
        timeout_ms,
    ) {
        SmtResult::Proved => {}
        SmtResult::Refuted { witness, .. } => {
            failures.push(FailureDiagnostic {
                witness,
                ..diagnostic(
                    "PackedAttentionLayoutMismatch",
                    "packed attention access or guard differs from the paged GQA layout",
                )
            });
            return false;
        }
        other => {
            inconclusives.push(diagnostic(
                "PackedAttentionInconclusive",
                &format!("could not prove packed attention layout: {other:?}"),
            ));
            return false;
        }
    }
    discharge_online_softmax_ufnra(
        &m,
        &l,
        &o,
        "packed BF16 warp attention",
        line,
        true,
        mode,
        timeout_ms,
        failures,
        inconclusives,
    )
}
