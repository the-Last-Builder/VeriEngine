//! Untrusted PTX lifting and candidate construction for `general_num`. The checker proves
//! closure of the numerical IR, not correctness of this decoder, pointer bounds, initialization,
//! synchronization or lane participation. A successful synthesis is **not** a verdict.

use crate::ptx::{
    DType, MmaDescriptor, MmaKind, Operand, PredGuard, PtxEntry, PtxInst, PtxStmt,
    abi::{ResolvedParamTarget, resolve_entry_params},
    ast::{ptx_elem_bytes, ptx_vec_len},
    cfg::validate_cfg,
    normalize::normalize_entry,
    parse_ptx,
};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_certified::general_num::{
    CfgNumericsCert, EdgeGuard, ExtendedInterval as Iv, LoopBound, NumBlock, NumCfgProgram,
    NumDType as Ty, NumInst as Inst, extended_join as interval_join,
    extended_subset as interval_subset, step,
};
use verikernel_certified::numerics::{
    CoreDy as Dy, core_dy_from_int, core_dy_one, core_dy_zero, dy_le, dy_lt, dy_max, dy_min,
};
use verikernel_certified::{CmpOp, CoreValueRange, HwNumericProfile, hw_profile};
use verikernel_spec_io::{
    BufferAccess, LaunchBinding, OpSpec, ParamSpec, SpecDType, f64_to_dy_exact,
    f64_to_dy_round_neg_inf, f64_to_dy_round_up,
};

/// Inputs to `verikernel_certified::general_num::check_cfg_numerics_cert`.
#[derive(Debug)]
pub struct SynthesizedNumerics {
    pub buf_ranges: Vec<(u32, Option<CoreValueRange>, bool)>,
    pub prog: NumCfgProgram,
    pub cert: CfgNumericsCert,
}

type Buffer = (u32, Option<CoreValueRange>, bool);
type Slot = Option<Iv>;

/// Lift the specified entry. Only finite F16 and E4M3 inputs have implicit bounds.
/// Return partial fixed points for rejection by the certified checker.
pub fn synthesize_cfg_numerics(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<SynthesizedNumerics, String> {
    let module = parse_ptx(ptx).map_err(|errors| {
        errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    let arch = launch
        .parsed_target_arch()
        .ok_or_else(|| format!("unknown target {}", launch.target_sm))?;
    if module.target.to_string() != launch.target_sm {
        return Err(format!(
            "expected target {}, got {}",
            launch.target_sm, module.target
        ));
    }
    let mut entries = module.entries.iter().filter(|e| e.name == launch.entry);
    let entry = entries
        .next()
        .ok_or_else(|| format!("missing PTX entry {}", launch.entry))?;
    if entries.next().is_some() {
        return Err(format!("duplicate PTX entry {}", launch.entry));
    }
    let normalized = normalize_entry(&module, entry).map_err(|e| e.to_string())?;
    let entry = &normalized.entry;
    let bindings = resolve_entry_params(entry, spec, launch).map_err(|e| e.to_string())?;
    let mut params = BTreeMap::new();
    let mut buf_ranges = Vec::new();
    let mut uint_bounds = BTreeMap::new();
    for (idx, param) in spec.params.iter().enumerate() {
        let (range, writable) = match param {
            ParamSpec::Buffer {
                value_range,
                access,
                ..
            } => (value_range, *access != BufferAccess::In),
            ParamSpec::Scalar {
                dtype: SpecDType::U32,
                binds_dim: Some(dim),
                positive,
                ..
            } => {
                if let Some((lo, hi)) = spec.dims.get(dim).and_then(|d| d.admissible_bounds())
                    && let (Ok(lo), Ok(hi)) = (u32::try_from(lo), u32::try_from(hi))
                {
                    let lo = lo.max(u32::from(*positive));
                    uint_bounds.insert(idx as u32, (lo, hi));
                    buf_ranges.push((
                        idx as u32,
                        Some(CoreValueRange {
                            lo: core_dy_from_int(lo.into()),
                            hi: core_dy_from_int(hi.into()),
                        }),
                        false,
                    ));
                }
                continue;
            }
            ParamSpec::Scalar {
                value_range, dtype, ..
            } if dtype.is_float_or_quant() => (value_range, false),
            _ => continue,
        };
        let range = match range {
            Some(v) => Some(CoreValueRange {
                lo: f64_to_dy_round_neg_inf(v.min)
                    .ok_or_else(|| format!("invalid lower bound for {}", param.name()))?,
                hi: f64_to_dy_round_up(v.max)
                    .ok_or_else(|| format!("invalid upper bound for {}", param.name()))?,
            }),
            None => match param {
                ParamSpec::Buffer {
                    access: BufferAccess::InOut,
                    dtype: ty @ (SpecDType::F16 | SpecDType::E4m3),
                    ..
                } => {
                    // The checker cannot infer readability from the writable bit alone.
                    let cap = if *ty == SpecDType::F16 { 65504 } else { 448 };
                    Some(CoreValueRange {
                        lo: core_dy_from_int(-cap),
                        hi: core_dy_from_int(cap),
                    })
                }
                _ => None,
            },
        };
        buf_ranges.push((idx as u32, range, writable));
    }
    for binding in bindings {
        let fact = match binding.target {
            ResolvedParamTarget::ZeroConst => Fact::Uint(0, 0),
            ResolvedParamTarget::SpecParam { spec_idx } => match &spec.params[spec_idx] {
                ParamSpec::Buffer { dtype, .. } => Fact::Global(spec_idx as u32, dtype_of(*dtype)?),
                ParamSpec::Scalar {
                    dtype: SpecDType::U32,
                    ..
                } if uint_bounds.contains_key(&(spec_idx as u32)) => {
                    Fact::Scalar(spec_idx as u32, Ty::U32)
                }
                ParamSpec::Scalar {
                    dtype: SpecDType::U32,
                    binds_dim,
                    positive,
                    ..
                } => {
                    let (lo, hi) = binds_dim
                        .as_ref()
                        .and_then(|name| spec.dims.get(name))
                        .and_then(|d| d.admissible_bounds())
                        .unwrap_or((0, u64::MAX));
                    Fact::Uint(
                        u32::try_from(lo).unwrap_or(0).max(u32::from(*positive)),
                        u32::try_from(hi).unwrap_or(u32::MAX),
                    )
                }
                ParamSpec::Scalar { dtype, .. } => Fact::Scalar(spec_idx as u32, dtype_of(*dtype)?),
            },
            _ => return Err(format!("unsupported ABI binding for {}", binding.ptx_name)),
        };
        params.insert(binding.ptx_name, fact);
    }
    validate_cfg(entry).map_err(|e| e.to_string())?;
    let mut cfg = build_cfg(entry)?;
    expand_counted_loops(&mut cfg);
    let mut lift = Lift {
        params,
        uint_bounds,
        shared: vec![None; entry.shared.len()],
        ..Lift::default()
    };
    for (id, p) in spec.params.iter().enumerate() {
        if let ParamSpec::Buffer {
            dtype: SpecDType::U32,
            access: BufferAccess::In,
            value_range: Some(v),
            ..
        } = p
        {
            lift.uint_bounds
                .insert(id as u32, (v.min.floor() as u32, v.max.ceil() as u32));
        }
    }
    let mut initial = Facts::new();
    for (idx, reg) in ["%tid.x", "%tid.y", "%tid.z"].iter().enumerate() {
        initial.insert(reg, Fact::Uint(0, launch.block[idx].saturating_sub(1)));
    }
    for (id, decl) in entry.shared.iter().enumerate() {
        initial.insert(&decl.name, Fact::Shared(id as u32));
        lift.shared[id] = match decl.elem_type.as_str() {
            "f32" => Some(Ty::F32),
            "u32" => Some(Ty::U32),
            _ => None,
        };
    }
    let mut prog = lift.program(&cfg, initial)?;
    let cert = propagate(
        hw_profile(arch),
        &buf_ranges,
        &mut prog,
        lift.width as usize,
        entry.shared.len(),
    )?;
    Ok(SynthesizedNumerics {
        buf_ranges,
        prog,
        cert,
    })
}

fn dtype_of(dtype: SpecDType) -> Result<Ty, String> {
    match dtype {
        SpecDType::F32 => Ok(Ty::F32),
        SpecDType::Bf16 => Ok(Ty::BF16),
        SpecDType::F16 => Ok(Ty::F16),
        SpecDType::E4m3 => Ok(Ty::E4M3),
        SpecDType::U32 => Ok(Ty::U32),
        _ => Err(format!("unsupported numerical dtype {dtype:?}")),
    }
}

#[derive(Clone, Default)]
struct Block<'a> {
    insts: Vec<&'a PtxInst>,
    // When predicated, the first edge is taken and the second falls through.
    succs: Vec<usize>,
    guard: Option<&'a PredGuard>,
}

// The parser's CFG validator does not export its block representation. Retain the original
// branch order and make predicated non-branches explicit diamonds, including stores.
fn build_cfg(entry: &PtxEntry) -> Result<Vec<Block<'_>>, String> {
    let mut blocks = Vec::new();
    let mut labels = BTreeMap::new();
    let mut branches = Vec::new();
    let mut block = Block::default();
    for stmt in &entry.stmts {
        match stmt {
            PtxStmt::Label { name, .. } => {
                if !block.insts.is_empty() {
                    block.succs.push(blocks.len() + 1);
                    blocks.push(std::mem::take(&mut block));
                }
                labels.insert(name, blocks.len());
            }
            PtxStmt::Inst(i) if matches!(i.opcode.as_str(), "bra" | "ret" | "exit") => {
                if i.opcode == "bra" {
                    let [Operand::Ident(name)] = i.operands.as_slice() else {
                        return Err(format!("ptx:{}: invalid branch {i}", i.line));
                    };
                    branches.push((blocks.len(), name));
                    block.succs.push(0);
                    block.guard = i.guard.as_ref();
                }
                if i.guard.is_some() && i.opcode != "bra" {
                    // A predicated return has a real taken exit and a guarded fallthrough.
                    block.guard = i.guard.as_ref();
                    block.succs = vec![blocks.len() + 1, blocks.len() + 2];
                    blocks.push(std::mem::take(&mut block));
                    blocks.push(Block::default());
                } else {
                    if i.guard.is_some() {
                        block.succs.push(blocks.len() + 1);
                    }
                    blocks.push(std::mem::take(&mut block));
                }
            }
            PtxStmt::Inst(i) if i.guard.is_some() => {
                let next = blocks.len() + 1;
                block.guard = i.guard.as_ref();
                block.succs = vec![next, next + 1];
                blocks.push(std::mem::take(&mut block));
                blocks.push(Block {
                    insts: vec![i],
                    succs: vec![next + 1],
                    guard: None,
                });
            }
            PtxStmt::Inst(i) => block.insts.push(i),
            _ => {}
        }
    }
    for (idx, name) in branches {
        blocks[idx].succs[0] = *labels
            .get(name)
            .ok_or_else(|| format!("missing label {name}"))?;
    }
    if blocks.is_empty()
        || !block.insts.is_empty()
        || blocks.iter().any(|b| b.succs.contains(&blocks.len()))
    {
        blocks.push(block);
    }
    Ok(blocks)
}

fn writes(i: &PtxInst, name: &str) -> bool {
    let mut writes = false;
    if let Some(dst) = i.operands.first() {
        dst.for_each_defined_reg(|reg| writes |= reg == name);
    }
    writes
}

// A trip limit can be shared by several loops. Walk back to the last definition on
// each path rather than using a textual search that could cross a bypassing branch.
fn reaching_constant(cfg: &[Block<'_>], before: usize, name: &str) -> Option<u32> {
    let mut seen = BTreeSet::new();
    let mut work = vec![before];
    let mut value = None;
    while let Some(b) = work.pop() {
        if !seen.insert(b) {
            continue;
        }
        if let Some(i) = cfg[b].insts.iter().rev().find(|i| writes(i, name)) {
            let [_, Operand::ImmInt(v)] = i.operands.as_slice() else {
                return None;
            };
            let n = u32::try_from(*v).ok()?;
            if i.full_mnemonic() != "mov.u32" || value.is_some_and(|prev| prev != n) {
                return None;
            }
            value = Some(n);
        } else if b == 0 {
            return None;
        } else {
            work.extend(
                cfg.iter()
                    .enumerate()
                    .filter_map(|(p, block)| block.succs.contains(&b).then_some(p)),
            );
        }
    }
    value
}

// Only a single-entry forward body with an unavoidable constant increment and a nonwrapping
// counter can be expanded. All other loops retain their back edges and need inductive rows.
fn counted_loop(cfg: &[Block<'_>], h: usize) -> Option<(usize, usize)> {
    let header = &cfg[h];
    let [test] = header.insts.as_slice() else {
        return None;
    };
    let [Operand::Reg(pred), Operand::Reg(counter), limit] = test.operands.as_slice() else {
        return None;
    };
    let [exit, body] = header.succs.as_slice() else {
        return None;
    };
    let guard = header.guard?;
    if !guard.negated
        || guard.pred_reg != *pred
        || test.full_mnemonic() != "setp.lt.u32"
        || *body != h + 1
        || *exit <= *body
        || cfg[h - 1].succs != [h]
    {
        return None;
    }
    let latch = exit - 1;
    if cfg[latch].succs != [h] {
        return None;
    }
    for (b, block) in cfg.iter().enumerate() {
        if (*body..latch).contains(&b) {
            if block.succs.is_empty() || block.succs.iter().any(|&s| s <= b || s > latch) {
                return None;
            }
        } else if b != h
            && b != latch
            && b != h - 1
            && block.succs.iter().any(|s| (h..=latch).contains(s))
        {
            return None;
        }
    }
    let start = reaching_constant(cfg, h - 1, counter)?;
    let end = match limit {
        Operand::Reg(r) => reaching_constant(cfg, h - 1, r)?,
        Operand::ImmInt(v) => u32::try_from(*v).ok()?,
        _ => return None,
    };
    let mut step = None;
    for (idx, block) in cfg[*body..=latch].iter().enumerate() {
        for i in &block.insts {
            if matches!(limit, Operand::Reg(r) if writes(i, r)) {
                return None;
            }
            if writes(i, counter) {
                let [_, Operand::Reg(src), Operand::ImmInt(n)] = i.operands.as_slice() else {
                    return None;
                };
                if step.is_some()
                    || idx + body != latch
                    || src != counter
                    || i.full_mnemonic() != "add.u32"
                {
                    return None;
                }
                step = Some(u32::try_from(*n).ok().filter(|n| *n != 0)?);
            }
        }
    }
    let step = step?;
    let trips = end.checked_sub(start)?.div_ceil(step);
    start.checked_add(trips.checked_mul(step)?)?;
    (1..=64).contains(&trips).then_some((latch, trips as usize))
}

// Only summarize a straight-line, single-entry body. Its immutable input limit
// survives the provenance fixed point, and each iteration executes exactly one
// nonwrapping counter update. The checker independently bounds the replay count.
fn bounded_body(cfg: &[Block<'_>], h: usize, facts: &Facts<'_>) -> Option<LoopBound> {
    let head = &cfg[h];
    let [test] = head.insts.as_slice() else {
        return None;
    };
    let [
        Operand::Reg(pred),
        Operand::Reg(counter),
        Operand::Reg(limit),
    ] = test.operands.as_slice()
    else {
        return None;
    };
    let Fact::LoadedUint(limit_buf, lo, hi) = *facts.get(limit.as_str())? else {
        return None;
    };
    let guard = head.guard?;
    if lo == 0
        || lo > hi
        || !guard.negated
        || guard.pred_reg != *pred
        || test.full_mnemonic() != "setp.lt.u32"
        || head.succs != [h + 2, h + 1]
        || cfg.get(h + 1)?.succs != [h]
        || cfg[h - 1].succs != [h]
        || cfg.iter().enumerate().any(|(i, b)| {
            (i != h && b.succs.contains(&(h + 1)))
                || (i != h - 1 && i != h + 1 && b.succs.contains(&h))
        })
        || reaching_constant(cfg, h - 1, counter)? != 0
    {
        return None;
    }
    let mut stride = None;
    for i in &cfg[h + 1].insts {
        if writes(i, limit) {
            return None;
        }
        if writes(i, counter) {
            let [_, Operand::Reg(src), Operand::ImmInt(n)] = i.operands.as_slice() else {
                return None;
            };
            if stride.is_some() || src != counter || i.full_mnemonic() != "add.u32" {
                return None;
            }
            stride = Some(u32::try_from(*n).ok().filter(|v| *v > 0)?);
        }
    }
    let stride = stride?;
    let max_iters = hi.div_ceil(stride);
    max_iters.checked_mul(stride)?;
    (max_iters <= 512).then_some(LoopBound {
        limit_buf,
        stride,
        max_iters,
    })
}

fn expand_counted_loops(cfg: &mut Vec<Block<'_>>) {
    for h in 1..cfg.len() {
        let Some((latch, trips)) = counted_loop(cfg, h) else {
            continue;
        };
        let body = h + 1;
        let size = latch - h;
        if cfg.len() + size * (trips - 1) > 4096 {
            continue;
        }
        cfg[h].guard = None;
        cfg[h].succs = vec![body];
        let mut tail = latch;
        for _ in 1..trips {
            let base = cfg.len();
            cfg[tail].succs = vec![base];
            cfg.extend_from_within(body..=latch);
            tail = cfg.len() - 1;
            for block in &mut cfg[base..tail] {
                for s in &mut block.succs {
                    *s += base - body;
                }
            }
        }
        cfg[tail].succs = vec![latch + 1];
    }
}

// One numerical register represents the hull of all the like-typed elements in one PTX
// register, including both halves of a packed conversion. Integer address calculations are
// not floating-point transfers; retain their provenance and conservative conversion bounds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fact {
    Global(u32, Ty),
    Shared(u32),
    Scalar(u32, Ty),
    Uint(u32, u32),
    LoadedUint(u32, u32, u32),
    Data(Ty, u32),
    Literal(u32),
    WidenedBf16,
    Saturated,
    Magic,
    Compare { reg: u32, bound: Dy, ge: bool },
}

const UINT: Fact = Fact::Uint(0, u32::MAX);
const FLOAT: Fact = Fact::Data(Ty::F32, 1);
type Facts<'a> = BTreeMap<&'a str, Fact>;

impl Fact {
    fn storage(self) -> Option<(Ty, u32)> {
        match self {
            Self::Data(ty, n) => Some((ty, n)),
            Self::Literal(_) | Self::WidenedBf16 | Self::Saturated | Self::Magic => {
                Some((Ty::F32, 1))
            }
            Self::Uint(..) | Self::LoadedUint(..) => Some((Ty::U32, 1)),
            _ => None,
        }
    }

    fn exact_bf16(self) -> bool {
        self == Self::WidenedBf16 || matches!(self, Self::Literal(bits) if bits & 0xffff == 0)
    }

    fn merge(self, other: Self) -> Option<Self> {
        if self == other {
            return Some(self);
        }
        if self.exact_bf16() && other.exact_bf16() {
            return Some(Self::WidenedBf16);
        }
        let (ty, n) = self.storage()?;
        if other.storage()? != (ty, n) {
            return None;
        }
        Some(if ty == Ty::U32 {
            UINT
        } else {
            Self::Data(ty, n)
        })
    }
}

fn elem_bytes(ty: Ty) -> u32 {
    match ty {
        Ty::F32 | Ty::U32 => 4,
        Ty::F16 | Ty::BF16 => 2,
        Ty::E4M3 => 1,
    }
}

fn literal(bits: u32) -> Dy {
    // A nonfinite PTX literal has no finite dyadic representation. Keep an explicit
    // out-of-format exponent so the checker rejects the instruction even if it is dead.
    f64_to_dy_exact(f32::from_bits(bits) as f64).unwrap_or(Dy {
        m: if bits >> 31 == 0 { 1 } else { -1 },
        e: 128,
    })
}

fn reg(op: &Operand) -> Result<&str, String> {
    match op {
        Operand::Reg(r) | Operand::DualReg(r, _) => Ok(r),
        _ => Err(format!("expected register, got {op}")),
    }
}

fn fields(op: &Operand) -> &[Operand] {
    match op {
        Operand::Tuple(v) => v,
        _ => std::slice::from_ref(op),
    }
}

#[derive(Default)]
struct Lift<'a> {
    params: BTreeMap<String, Fact>,
    shared: Vec<Option<Ty>>,
    uint_bounds: BTreeMap<u32, (u32, u32)>,
    facts: Facts<'a>,
    ids: BTreeMap<&'a str, u32>,
    width: u32,
    scratch: Vec<u32>,
    used: usize,
    insts: Vec<Inst>,
}

impl<'a> Lift<'a> {
    fn id(&mut self, name: &'a str) -> u32 {
        *self.ids.entry(name).or_insert_with(|| {
            let id = self.width;
            self.width += 1;
            id
        })
    }

    fn temp(&mut self) -> u32 {
        if self.used == self.scratch.len() {
            self.scratch.push(self.width);
            self.width += 1;
        }
        self.used += 1;
        self.scratch[self.used - 1]
    }

    fn constant(&mut self, val: Dy) -> u32 {
        let dst = self.temp();
        self.insts.push(Inst::ConstF32 { dst, val });
        dst
    }

    fn assign(&mut self, name: &'a str, fact: Fact) {
        if self.facts.insert(name, fact).is_some()
            && let Some(id) = self.ids.get(name)
        {
            self.facts
                .retain(|_, f| !matches!(f, Fact::Compare { reg, .. } if reg == id));
        }
    }

    fn fact(&self, op: &Operand) -> Option<Fact> {
        match op {
            Operand::Reg(r) | Operand::Ident(r) | Operand::Mem { base: r, .. } => {
                self.facts.get(r.as_str()).copied()
            }
            Operand::ImmF32Bits(bits) => Some(Fact::Literal(*bits)),
            Operand::ImmInt(n) => Some(Fact::Uint(*n as u32, *n as u32)),
            _ => None,
        }
    }

    fn source(&mut self, op: &'a Operand, ty: Ty, n: u32) -> Result<u32, String> {
        let fact = self.fact(op);
        if fact.and_then(Fact::storage) != Some((ty, n)) {
            return Err(format!("expected {n} x {ty:?} at {op}, got {fact:?}"));
        }
        match (op, fact) {
            (Operand::ImmF32Bits(0xff80_0000), _) => {
                let dst = self.temp();
                self.insts.push(Inst::ConstNegInf { dst });
                Ok(dst)
            }
            (Operand::ImmF32Bits(bits), _) => Ok(self.constant(literal(*bits))),
            (_, Some(Fact::Uint(lo, hi))) => {
                // The interval abstraction has no integer ALU. A choice of the endpoints
                // gives exactly its unsigned range, including wraparound when unknown.
                let a = self.constant(core_dy_from_int(i64::from(lo)));
                if hi == lo {
                    return Ok(a);
                }
                let b = self.constant(core_dy_from_int(i64::from(hi)));
                let dst = self.temp();
                self.insts.push(Inst::Selp { dst, a, b });
                Ok(dst)
            }
            _ => Ok(self.id(reg(op)?)),
        }
    }

    fn hull(&mut self, ops: &'a [Operand], ty: Ty, n: u32) -> Result<u32, String> {
        let (first, rest) = ops.split_first().ok_or("empty PTX vector")?;
        let mut a = self.source(first, ty, n)?;
        for op in rest {
            let b = self.source(op, ty, n)?;
            let dst = self.temp();
            self.insts.push(Inst::Selp { dst, a, b });
            a = dst;
        }
        Ok(a)
    }

    fn program(&mut self, cfg: &[Block<'a>], initial: Facts<'a>) -> Result<NumCfgProgram, String> {
        let mut blocks: Vec<_> = (0..cfg.len())
            .map(|id| NumBlock {
                loop_bound: None,
                id: id as u32,
                insts: Vec::new(),
                succs: Vec::new(),
            })
            .collect();
        let mut entries = vec![None; cfg.len()];
        entries[0] = Some(initial);
        let mut work = BTreeSet::from([0]);
        while let Some(idx) = work.pop_first() {
            let block = &cfg[idx];
            self.facts = entries[idx].clone().ok_or("missing block provenance")?;
            for i in &block.insts {
                self.used = 0;
                self.instruction(i)
                    .map_err(|e| format!("ptx:{}: {i} {e}", i.line))?;
            }
            let out = &mut blocks[idx];
            out.insts = std::mem::take(&mut self.insts);
            out.succs.clear();
            for (edge, &s) in block.succs.iter().enumerate() {
                let mut guard = EdgeGuard::None;
                if let Some(g) = block.guard
                    && let Some(&Fact::Compare { reg, bound, ge }) =
                        self.facts.get(g.pred_reg.as_str())
                {
                    guard = if ge ^ g.negated ^ (edge == 1) {
                        EdgeGuard::RegGe { reg, bound }
                    } else {
                        EdgeGuard::RegLe { reg, bound }
                    };
                }
                out.succs.push((s as u32, guard));
                if let Some(entry) = &mut entries[s] {
                    let mut changed = false;
                    entry.retain(|name, prev| {
                        let merged = self.facts.get(name).and_then(|&fact| prev.merge(fact));
                        changed |= merged != Some(*prev);
                        if let Some(f) = merged {
                            *prev = f;
                        }
                        merged.is_some()
                    });
                    if changed {
                        work.insert(s);
                    }
                } else {
                    entries[s] = Some(self.facts.clone());
                    work.insert(s);
                }
            }
        }
        for h in 1..cfg.len() {
            if let Some(facts) = &entries[h]
                && let Some(bound) = bounded_body(cfg, h, facts)
            {
                blocks[h].succs = vec![((h + 1) as u32, EdgeGuard::None)];
                blocks[h + 1].succs = vec![((h + 2) as u32, EdgeGuard::None)];
                blocks[h + 1].loop_bound = Some(bound);
            }
        }
        Ok(NumCfgProgram { blocks })
    }

    fn shared_type(&mut self, region: u32, ty: Ty) -> Result<(), String> {
        let prev = self.shared[region as usize].get_or_insert(ty);
        if *prev != ty {
            return Err(format!(
                "shared region {region}: conflicting {prev:?} and {ty:?}"
            ));
        }
        Ok(())
    }

    fn memory(
        &mut self,
        i: &'a PtxInst,
        values: &'a Operand,
        addr: &'a Operand,
    ) -> Result<(), String> {
        let load = i.opcode != "st";
        if i.has_modifier("param") && load {
            let Operand::Mem { base, offset: 0 } = addr else {
                return Err("expected parameter address".into());
            };
            let mut fact = *self
                .params
                .get(base)
                .ok_or_else(|| format!("unbound parameter {base}"))?;
            let name = reg(values)?;
            if let Fact::Scalar(buf_id, dtype) = fact {
                let dst = self.id(name);
                self.insts.push(Inst::LoadGlobal { dst, buf_id, dtype });
                fact = match self.uint_bounds.get(&buf_id) {
                    Some(&(lo, hi)) => Fact::LoadedUint(buf_id, lo, hi),
                    None => Fact::Data(dtype, 1),
                };
            }
            self.assign(name, fact);
            return Ok(());
        }
        let matrix = i.opcode == "ldmatrix";
        let values = fields(values);
        let bytes = if matrix {
            4
        } else {
            ptx_elem_bytes(i).ok_or("missing memory type")?
        };
        if !matrix && values.len() != ptx_vec_len(i) as usize {
            return Err("invalid PTX vector length".into());
        }
        let (id, dtype, shared) = match self.fact(addr) {
            Some(Fact::Global(id, ty)) if i.has_modifier("global") && !matrix => (id, ty, false),
            Some(Fact::Shared(id)) if i.has_modifier("shared") => {
                if !load {
                    let ty = values
                        .first()
                        .and_then(|v| self.fact(v))
                        .and_then(Fact::storage)
                        .ok_or("untyped shared store")?
                        .0;
                    self.shared_type(id, ty)?;
                }
                let ty = self.shared[id as usize].ok_or("unknown shared element type")?;
                (id, ty, true)
            }
            _ => return Err(format!("unknown or ambiguous address provenance at {addr}")),
        };
        if !bytes.is_multiple_of(elem_bytes(dtype)) || (i.has_modifier("f32") && dtype != Ty::F32) {
            return Err(format!("memory access incompatible with {dtype:?}"));
        }
        let n = bytes / elem_bytes(dtype);
        for v in values {
            if load {
                let name = reg(v)?;
                let dst = self.id(name);
                self.insts.push(if shared {
                    Inst::LoadShared { dst, region_id: id }
                } else {
                    Inst::LoadGlobal {
                        dst,
                        buf_id: id,
                        dtype,
                    }
                });
                let fact = match (!shared, self.uint_bounds.get(&id)) {
                    (true, Some(&(lo, hi))) => Fact::LoadedUint(id, lo, hi),
                    _ => Fact::Data(dtype, n),
                };
                self.assign(name, fact);
            } else {
                let src = self.source(v, dtype, n)?;
                self.insts.push(if shared {
                    Inst::StoreShared { src, region_id: id }
                } else {
                    Inst::StoreGlobal {
                        src,
                        buf_id: id,
                        dtype,
                    }
                });
            }
        }
        Ok(())
    }

    fn async_copy(&mut self, ops: &'a [Operand]) -> Result<(), String> {
        let [dest, src, Operand::ImmInt(size), rest @ ..] = ops else {
            return Err("invalid copy operands".into());
        };
        let (Some(Fact::Shared(region_id)), Some(Fact::Global(buf_id, dtype))) =
            (self.fact(dest), self.fact(src))
        else {
            return Err("unknown asynchronous copy provenance".into());
        };
        self.shared_type(region_id, dtype)?;
        let dst = self.temp();
        self.insts.push(Inst::LoadGlobal { dst, buf_id, dtype });
        self.insts.push(Inst::StoreShared {
            src: dst,
            region_id,
        });
        if let [length] = rest {
            let full = matches!(self.fact(length), Some(Fact::Uint(lo, hi)) if lo == hi && i64::from(lo) == *size);
            if !full {
                let src = self.constant(core_dy_zero());
                self.insts.push(Inst::StoreShared { src, region_id });
            }
        } else if !rest.is_empty() {
            return Err("unsupported copy modifiers".into());
        }
        Ok(())
    }

    fn matrix(&mut self, i: &'a PtxInst) -> Result<(), String> {
        let desc = MmaDescriptor::parse(i)?;
        let ty = match desc.kind {
            MmaKind::M16N8K16Bf16 => Ty::BF16,
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: false,
                b_is_e5m2: false,
            } => Ty::E4M3,
            _ => return Err("unsupported MMA input type".into()),
        };
        let [
            Operand::Tuple(d),
            Operand::Tuple(a),
            Operand::Tuple(b),
            Operand::Tuple(c),
        ] = i.operands.as_slice()
        else {
            return Err("invalid MMA operands".into());
        };
        if desc.d_dtype != DType::F32
            || desc.c_dtype != DType::F32
            || (d.len(), a.len(), b.len(), c.len()) != (4, 4, 2, 4)
        {
            return Err("expected four F32 accumulators and four/two input words".into());
        }
        let n = 4 / elem_bytes(ty);
        let a_iv_reg = self.hull(a, ty, n)?;
        let b_iv_reg = self.hull(b, ty, n)?;
        let mut results = Vec::new();
        for (out, input) in d.iter().zip(c) {
            let acc = self.source(input, Ty::F32, 1)?;
            let dst = self.temp();
            self.insts.push(if ty == Ty::BF16 {
                Inst::MmaBf16Step {
                    dst,
                    a_iv_reg,
                    b_iv_reg,
                    acc,
                    k_len: 16,
                }
            } else {
                Inst::MmaE4m3Step {
                    dst,
                    a_iv_reg,
                    b_iv_reg,
                    acc,
                    k_len: 32,
                }
            });
            results.push((reg(out)?, dst));
        }
        // The four destinations are simultaneous even when C overlaps D.
        for (name, src) in results {
            let dst = self.id(name);
            self.insts.push(Inst::Mov { dst, src });
            self.assign(name, FLOAT);
        }
        Ok(())
    }

    fn move_value(
        &mut self,
        out: &'a Operand,
        input: &'a Operand,
        float: bool,
    ) -> Result<(), String> {
        if let Operand::Tuple(parts) = input {
            let (ty, n) = parts
                .first()
                .and_then(|p| self.fact(p))
                .and_then(Fact::storage)
                .ok_or("missing packed source")?;
            if n * elem_bytes(ty) * parts.len() as u32 != 4 {
                return Err("invalid packed move".into());
            }
            let src = self.hull(parts, ty, n)?;
            let name = reg(out)?;
            let dst = self.id(name);
            self.insts.push(Inst::Mov { dst, src });
            self.assign(name, Fact::Data(ty, n * parts.len() as u32));
            return Ok(());
        }
        let fact = self
            .fact(input)
            .or_else(|| match input {
                Operand::Reg(r) if r == "%laneid" => Some(Fact::Uint(0, 31)),
                Operand::Reg(r)
                    if r.starts_with("%tid.")
                        || r.starts_with("%ctaid.")
                        || r.starts_with("%ntid.")
                        || r.starts_with("%nctaid.") =>
                {
                    Some(UINT)
                }
                _ => None,
            })
            .ok_or_else(|| format!("unknown move source {input}"))?;
        if float && fact.storage() != Some((Ty::F32, 1)) {
            return Err("unrecognized float bitcast".into());
        }
        if matches!(fact, Fact::Shared(_) | Fact::Global(..) | Fact::Uint(..)) {
            self.assign(reg(out)?, fact);
            return Ok(());
        }
        let (ty, n) = fact.storage().ok_or("expected numerical move")?;
        let parts = fields(out);
        if parts.is_empty() || !n.is_multiple_of(parts.len() as u32) {
            return Err("incompatible unpacked type".into());
        }
        for part in parts {
            if *part == Operand::Discard {
                continue;
            }
            let name = reg(part)?;
            let dst = self.id(name);
            let ins = match input {
                Operand::ImmF32Bits(0xff80_0000) => Inst::ConstNegInf { dst },
                Operand::ImmF32Bits(bits) => Inst::ConstF32 {
                    dst,
                    val: literal(*bits),
                },
                _ => Inst::Mov {
                    dst,
                    src: self.id(reg(input)?),
                },
            };
            self.insts.push(ins);
            self.assign(
                name,
                if parts.len() == 1 {
                    fact
                } else {
                    Fact::Data(ty, n / parts.len() as u32)
                },
            );
        }
        Ok(())
    }

    fn compare(&mut self, i: &'a PtxInst) -> Result<(), String> {
        let [output, a, b, rest @ ..] = i.operands.as_slice() else {
            return Err("malformed setp".into());
        };
        output.for_each_defined_reg(|name| {
            self.facts.remove(name);
        });
        if !i.has_modifier("f32") {
            return Ok(());
        }
        let lhs = self.source(a, Ty::F32, 1)?;
        let rhs = self.source(b, Ty::F32, 1)?;
        if !rest.is_empty() || i.has_modifier("ftz") {
            return Ok(());
        }
        let ge = match i.parse_setp_cmp() {
            Some(CmpOp::Ge | CmpOp::Gt) => true,
            Some(CmpOp::Le | CmpOp::Lt) => false,
            _ => return Ok(()),
        };
        // Strict comparisons can safely use closed endpoints on both edges.
        let (reg_id, bound, ge) = match (self.fact(a), self.fact(b)) {
            (Some(Fact::Literal(_)), Some(Fact::Literal(_))) => return Ok(()),
            (_, Some(Fact::Literal(bits))) => (lhs, literal(bits), ge),
            (Some(Fact::Literal(bits)), _) => (rhs, literal(bits), !ge),
            _ => return Ok(()),
        };
        self.assign(
            reg(output)?,
            Fact::Compare {
                reg: reg_id,
                bound,
                ge,
            },
        );
        Ok(())
    }

    fn convert(
        &mut self,
        mnemonic: &str,
        name: &'a str,
        args: &'a [Operand],
    ) -> Result<(), String> {
        let dst = self.id(name);
        let (op, fact) = match (mnemonic, args) {
            ("cvt.sat.f32.f32", [x]) => {
                // On finite F32 this saturation is exactly min(1,max(x,0)). Unlike
                // CvtSat01's unconditional [0,1] envelope, this retains narrow inputs
                // for the subsequent integer exponent extraction.
                let src = self.source(x, Ty::F32, 1)?;
                let sat = self.temp();
                let zero = self.constant(core_dy_zero());
                self.insts.push(Inst::Max {
                    dst: sat,
                    a: src,
                    b: zero,
                });
                let one = self.constant(core_dy_one());
                (
                    Inst::Min {
                        dst,
                        a: sat,
                        b: one,
                    },
                    Fact::Saturated,
                )
            }
            ("cvt.f32.bf16", [x]) => (
                Inst::Mov {
                    dst,
                    src: self.source(x, Ty::BF16, 1)?,
                },
                Fact::WidenedBf16,
            ),
            ("cvt.f32.f16", [x]) => (
                Inst::Mov {
                    dst,
                    src: self.source(x, Ty::F16, 1)?,
                },
                FLOAT,
            ),
            ("cvt.rn.f16x2.e4m3x2", [x]) => (
                Inst::Mov {
                    dst,
                    src: self.source(x, Ty::E4M3, 2)?,
                },
                Fact::Data(Ty::F16, 2),
            ),
            ("cvt.rn.bf16.f32", [_]) | ("cvt.rn.bf16x2.f32", [_, _]) => {
                let src = self.hull(args, Ty::F32, 1)?;
                // Repacking a widened BF16 (possibly selected against exact zero) is
                // bit-exact; charging a second cast error would break in-place copies.
                let cast = if args
                    .iter()
                    .all(|x| self.fact(x).is_some_and(Fact::exact_bf16))
                {
                    Inst::Mov { dst, src }
                } else {
                    Inst::CvtToBf16 { dst, src }
                };
                (cast, Fact::Data(Ty::BF16, args.len() as u32))
            }
            ("cvt.rn.satfinite.e4m3x2.f32", [_, _]) => {
                let src = self.hull(args, Ty::F32, 1)?;
                (Inst::CvtToE4m3Sat { dst, src }, Fact::Data(Ty::E4M3, 2))
            }
            ("cvt.rn.f32.u32", [x]) => {
                let (lo, hi) = match self.fact(x) {
                    Some(Fact::Uint(lo, hi) | Fact::LoadedUint(_, lo, hi)) => (lo, hi),
                    Some(Fact::Data(Ty::U32, 1)) => (0, u32::MAX),
                    _ => return Err("unknown unsigned conversion source".into()),
                };
                if lo == hi && hi <= 1 << 24 {
                    (
                        Inst::ConstF32 {
                            dst,
                            val: core_dy_from_int(i64::from(lo)),
                        },
                        Fact::Literal((lo as f32).to_bits()),
                    )
                } else {
                    (Inst::CvtU32ToF32 { dst, lo, hi }, FLOAT)
                }
            }
            ("cvt.rni.s32.f32", [x]) => {
                self.source(x, Ty::F32, 1)?;
                self.assign(name, UINT);
                return Ok(());
            }
            ("cvt.u64.u32", [_]) => {
                self.assign(name, UINT);
                return Ok(());
            }
            _ => return Err("unsupported conversion".into()),
        };
        self.insts.push(op);
        self.assign(name, fact);
        Ok(())
    }

    fn arithmetic(
        &mut self,
        i: &'a PtxInst,
        name: &'a str,
        args: &'a [Operand],
    ) -> Result<(), String> {
        if i.modifiers.iter().any(|m| match m.as_str() {
            "rn" | "f32" => false,
            "rm" | "rp" | "rz" => i.opcode != "fma",
            "approx" => !matches!(
                i.opcode.as_str(),
                "rcp" | "rsqrt" | "ex2" | "lg2" | "sin" | "cos"
            ),
            "ftz" => !matches!(i.opcode.as_str(), "ex2" | "lg2"),
            _ => true,
        }) {
            return Err("unsupported floating-point modifier".into());
        }
        let dst = self.id(name);
        let mut fact = FLOAT;
        let op = match args {
            [x] => {
                let src = self.source(x, Ty::F32, 1)?;
                match i.opcode.as_str() {
                    "neg" => Inst::Neg { dst, src },
                    "abs" => Inst::Abs { dst, src },
                    "rcp" => Inst::Rcp { dst, src },
                    "sqrt" => Inst::Sqrt { dst, src },
                    "rsqrt" => Inst::Rsqrt { dst, src },
                    "lg2" => Inst::Lg2 { dst, src },
                    "ex2" => Inst::Ex2 {
                        dst,
                        src,
                        ftz: i.has_modifier("ftz"),
                    },
                    "cos" => Inst::Cos { dst, src },
                    "sin" => Inst::Sin { dst, src },
                    _ => return Err("unsupported unary operation".into()),
                }
            }
            [x, y] => {
                let a = self.source(x, Ty::F32, 1)?;
                let b = self.source(y, Ty::F32, 1)?;
                match i.opcode.as_str() {
                    "add" => Inst::Add { dst, a, b },
                    "sub" => Inst::Sub { dst, a, b },
                    "mul" => Inst::Mul { dst, a, b },
                    "min" => Inst::Min { dst, a, b },
                    "max" => Inst::Max { dst, a, b },
                    "div" => Inst::Div {
                        dst,
                        num: a,
                        den: b,
                    },
                    _ => return Err("unsupported binary operation".into()),
                }
            }
            [x, y, z] if i.opcode == "fma" => {
                let a = self.source(x, Ty::F32, 1)?;
                let b = self.source(y, Ty::F32, 1)?;
                let c = self.source(z, Ty::F32, 1)?;
                if i.full_mnemonic() == "fma.rm.f32"
                    && self.fact(x) == Some(Fact::Saturated)
                    && self.fact(y) == Some(Fact::Literal(252f32.to_bits()))
                    && self.fact(z) == Some(Fact::Literal(0x4b40_0001))
                {
                    fact = Fact::Magic;
                }
                Inst::Fma { dst, a, b, c }
            }
            _ => return Err("unsupported F32 instruction".into()),
        };
        self.insts.push(op);
        self.assign(name, fact);
        Ok(())
    }

    fn exp_scale(&mut self, name: &'a str, x: &'a Operand) -> Result<(), String> {
        // The recognized directed FMA on sat(t) is exactly M+1+floor(252*sat(t)),
        // M=1.5*2^23. Its ULP is one; shifting its low bits left by 23 encodes
        // 2^(floor(252*sat(t))-126). The endpoints below express that *integer*
        // extraction, not a clamp on the residual exponent or on the SFU result.
        let a = self.source(x, Ty::F32, 1)?;
        let b = self.constant(literal(0x4b40_007f));
        let exp = self.temp();
        self.insts.push(Inst::Sub { dst: exp, a, b });
        let lo = self.constant(core_dy_from_int(-126));
        let hi = self.constant(core_dy_from_int(126));
        self.insts.push(Inst::Max {
            dst: exp,
            a: exp,
            b: lo,
        });
        self.insts.push(Inst::Min {
            dst: exp,
            a: exp,
            b: hi,
        });
        let dst = self.id(name);
        self.insts.push(Inst::BitCastExp2Scale {
            dst,
            clamped_exp_src: exp,
            min_exp: -126,
            max_exp: 126,
        });
        self.assign(name, FLOAT);
        Ok(())
    }

    fn uint_result(&self, op: &str, args: &[Operand]) -> Option<Fact> {
        let bound = |arg| match self.fact(arg) {
            Some(Fact::Uint(l, h) | Fact::LoadedUint(_, l, h)) => (l, h),
            _ => (0, u32::MAX),
        };
        let [a, b, rest @ ..] = args else {
            return None;
        };
        let (al, ah) = bound(a);
        let (bl, bh) = bound(b);
        let (lo, hi) = match op {
            "add.u32" => (al.checked_add(bl)?, ah.checked_add(bh)?),
            "sub.u32" => (al.checked_sub(bh)?, ah.checked_sub(bl)?),
            "mul.lo.u32" | "mad.lo.u32" => {
                let (cl, ch) = rest.first().map(bound).unwrap_or((0, 0));
                (
                    al.checked_mul(bl)?.checked_add(cl)?,
                    ah.checked_mul(bh)?.checked_add(ch)?,
                )
            }
            "shr.u32" => (
                al.checked_shr(bh).unwrap_or(0),
                ah.checked_shr(bl).unwrap_or(0),
            ),
            "and.b32" => (0, ah.min(bh)),
            "min.u32" => (al.min(bl), ah.min(bh)),
            "max.u32" => (al.max(bl), ah.max(bh)),
            _ => return None,
        };
        Some(Fact::Uint(lo, hi))
    }

    fn instruction(&mut self, i: &'a PtxInst) -> Result<(), String> {
        let ops = i.operands.as_slice();
        match (i.opcode.as_str(), ops) {
            ("ld" | "ldmatrix", [out, addr]) => return self.memory(i, out, addr),
            ("st", [addr, input]) => return self.memory(i, input, addr),
            ("bar", _) if i.has_modifier("sync") => return Ok(()),
            ("cp", _) if i.has_modifier("commit_group") || i.has_modifier("wait_group") => {
                return Ok(());
            }
            ("cp", _)
                if i.has_modifier("async")
                    && i.has_modifier("global")
                    && i.has_modifier("shared") =>
            {
                return self.async_copy(ops);
            }
            ("mma", _) => return self.matrix(i),
            ("mov", [out, input]) => return self.move_value(out, input, i.has_modifier("f32")),
            ("setp", _) => return self.compare(i),
            _ => {}
        }
        let (out, args) = ops.split_first().ok_or("missing destination")?;
        let name = reg(out)?;
        if let Operand::DualReg(_, pred) = out {
            self.facts.remove(pred.as_str());
        }
        let mnemonic = i.full_mnemonic();
        match (mnemonic.as_str(), args) {
            ("and.pred" | "or.pred" | "xor.pred" | "not.pred", _) => {
                self.facts.remove(name);
            }
            ("shl.b32", [x, Operand::ImmInt(23)]) if self.fact(x) == Some(Fact::Magic) => {
                return self.exp_scale(name, x);
            }
            ("selp.f32" | "selp.u32" | "selp.b32", [x, y, _]) => {
                let (ty, n) = self
                    .fact(x)
                    .and_then(Fact::storage)
                    .ok_or("untyped selection")?;
                let a = self.source(x, ty, n)?;
                let b = self.source(y, ty, n)?;
                let dst = self.id(name);
                self.insts.push(Inst::Selp { dst, a, b });
                let result = if [x, y]
                    .iter()
                    .all(|op| self.fact(op).is_some_and(Fact::exact_bf16))
                {
                    Fact::WidenedBf16
                } else {
                    Fact::Data(ty, n)
                };
                self.assign(name, result);
            }
            (
                "shfl.sync.bfly.b32" | "shfl.sync.idx.b32" | "shfl.sync.down.b32"
                | "shfl.sync.up.b32",
                [x, _, _, _],
            ) => {
                let (ty, n) = self
                    .fact(x)
                    .and_then(Fact::storage)
                    .ok_or("untyped shuffle")?;
                let src = self.source(x, ty, n)?;
                let dst = self.id(name);
                let shuffle = match (mnemonic.as_str(), args) {
                    (
                        "shfl.sync.bfly.b32",
                        [
                            _,
                            Operand::ImmInt(offset),
                            Operand::ImmInt(31),
                            Operand::ImmInt(0xffff_ffff),
                        ],
                    ) if (1..=31).contains(offset) && i.guard.is_none() => Inst::ShflXor {
                        dst,
                        src,
                        offset: *offset as u32,
                    },
                    _ => Inst::ShflBfly { dst, src },
                };
                self.insts.push(shuffle);
                self.assign(name, Fact::Data(ty, n));
            }
            _ if i.opcode == "cvt" => return self.convert(&mnemonic, name, args),
            _ if i.has_modifier("f32") => return self.arithmetic(i, name, args),
            ("cvta.to.global.u64" | "cvta.to.shared.u32", [x]) => {
                self.assign(name, self.fact(x).ok_or("unknown pointer")?)
            }
            ("add.u32" | "add.u64" | "xor.b32", [a, b]) => {
                let addresses = [self.fact(a), self.fact(b)]
                    .into_iter()
                    .flatten()
                    .filter(|f| matches!(f, Fact::Global(..) | Fact::Shared(_)))
                    .collect::<Vec<_>>();
                match addresses.as_slice() {
                    [] => self.assign(name, self.uint_result(&mnemonic, args).unwrap_or(UINT)),
                    [addr] => self.assign(name, *addr),
                    _ => return Err("ambiguous pointer sum".into()),
                }
            }
            ("mad.wide.u32" | "mad.lo.u32", [_, _, c]) => {
                let fact = match self.fact(c) {
                    Some(f @ (Fact::Global(..) | Fact::Shared(_))) => f,
                    _ => self.uint_result(&mnemonic, args).unwrap_or(UINT),
                };
                self.assign(name, fact);
            }
            (
                "mul.wide.u32" | "mul.lo.u32" | "sub.u32" | "sub.s32" | "shr.u32" | "shl.b32"
                | "min.u32" | "max.u32" | "and.b32" | "or.b32",
                [_, _],
            ) => self.assign(name, self.uint_result(&mnemonic, args).unwrap_or(UINT)),
            _ => return Err("unsupported numerical instruction".into()),
        }
        Ok(())
    }
}

fn grow(old: Iv, next: Iv, widen: bool, limit: Dy) -> Iv {
    if interval_subset(next, old) {
        return old;
    }
    if !widen {
        return interval_join(old, next);
    }
    Iv {
        allow_pos_inf: old.allow_pos_inf || next.allow_pos_inf,
        allow_neg_inf: old.allow_neg_inf || next.allow_neg_inf,
        lo: if dy_lt(next.lo, old.lo) {
            Dy {
                m: -limit.m,
                e: limit.e,
            }
        } else {
            old.lo
        },
        hi: if dy_lt(old.hi, next.hi) {
            limit
        } else {
            old.hi
        },
    }
}

fn propagate(
    hw: HwNumericProfile,
    buffers: &Vec<Buffer>,
    prog: &mut NumCfgProgram,
    width: usize,
    regions: usize,
) -> Result<CfgNumericsCert, String> {
    let count = prog.blocks.len();
    let register_count = width;
    let width = width + buffers.len() + regions;
    if count.saturating_mul(width) > 4_000_000 {
        return Err("numerical certificate exceeds row budget".into());
    }
    let mut rows: Vec<Vec<Slot>> = vec![vec![None; width]; count];
    let mut shared = vec![None; regions];
    let mut readers = vec![BTreeSet::new(); regions];
    for block in &prog.blocks {
        for &ins in &block.insts {
            if let Inst::LoadShared { region_id, .. } = ins {
                readers[region_id as usize].insert(block.id as usize);
            }
        }
    }
    let mut seen = vec![false; count];
    seen[0] = true;
    let mut visits = vec![0; count];
    let mut work = BTreeSet::from([0]);
    'work: while let Some(idx) = work.pop_first() {
        visits[idx] += 1;
        let block = &mut prog.blocks[idx];
        let mut regs = rows[idx].clone();
        let trips = block.loop_bound.map_or(1, |b| b.max_iters);
        for _ in 0..trips {
            for pc in 0..block.insts.len() {
                let ins = &mut block.insts[pc];
                // These are checked range parameters, not assumptions. Recompute after
                // every incoming change; general_num checks the final source against them.
                if let Inst::BitCastExp2Scale {
                    clamped_exp_src,
                    min_exp,
                    max_exp,
                    ..
                } = ins
                    && let Some(x) = regs[*clamped_exp_src as usize]
                {
                    *min_exp = (-126..=126)
                        .rev()
                        .find(|&k| dy_le(core_dy_from_int(i64::from(k)), x.lo))
                        .unwrap_or(-126);
                    *max_exp = (-126..=126)
                        .find(|&k| dy_le(x.hi, core_dy_from_int(i64::from(k))))
                        .unwrap_or(126);
                }
                match *ins {
                    Inst::StoreShared { src, region_id } if block.loop_bound.is_none() => {
                        let Some(iv) = regs[src as usize] else {
                            continue 'work;
                        };
                        let r = region_id as usize;
                        let next = shared[r]
                            .map_or(iv, |old| grow(old, iv, visits[idx] > 8, hw.f32_max_finite));
                        if shared[r] != Some(next) {
                            shared[r] = Some(next);
                            work.extend(readers[r].iter().copied().filter(|&b| seen[b]));
                        }
                    }
                    _ => {
                        if step(
                            hw,
                            buffers,
                            &shared,
                            &block.insts,
                            &rows[idx],
                            pc,
                            &mut regs,
                        )
                        .is_none()
                        {
                            continue 'work;
                        }
                    }
                }
            }
            for &(succ, guard) in &block.succs {
                let s = succ as usize;
                let mut changed = !seen[s];
                for (r, (slot, &from)) in rows[s].iter_mut().zip(&regs).enumerate() {
                    let from = from.map(|x| match guard {
                        EdgeGuard::RegGe { reg, bound } if reg as usize == r => Iv {
                            lo: dy_max(x.lo, bound),
                            allow_neg_inf: false,
                            ..x
                        },
                        EdgeGuard::RegLe { reg, bound } if reg as usize == r => Iv {
                            hi: dy_min(x.hi, bound),
                            allow_pos_inf: false,
                            ..x
                        },
                        _ => x,
                    });
                    // Absent on any predecessor means forgotten. Never turn a missing value
                    // into an interval merely because a later incoming edge defines it.
                    let next = if r >= register_count && (slot.is_none() || from.is_none()) {
                        slot.or(from)
                    } else if seen[s] {
                        slot.zip(from).map(|(old, iv)| {
                            grow(old, iv, visits[s] > 8 && s <= idx, hw.f32_max_finite)
                        })
                    } else {
                        from
                    };
                    changed |= *slot != next;
                    *slot = next;
                }
                if changed {
                    seen[s] = true;
                    work.insert(s);
                }
            }
        }
    }
    Ok(CfgNumericsCert {
        register_count,
        block_entry_regs: rows,
        smem_invariants: shared,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_certified::general_num::check_cfg_numerics_cert;
    use verikernel_certified::{CheckRejection, TargetArch};

    fn check(s: &SynthesizedNumerics) -> Result<(), CheckRejection> {
        check_cfg_numerics_cert(TargetArch::Sm120a, true, &s.buf_ranges, &s.prog, &s.cert)
    }

    fn fixture(body: &str, input: &str) -> Result<SynthesizedNumerics, String> {
        let spec: OpSpec = serde_json::from_value(serde_json::json!({
            "op_name":"run", "math":[], "numerics":{"mode":"exact_algebraic", "min_acc_dtype":"f32"},
            "params":[{"kind":"buffer", "name":"x", "access":"in", "dtype":input, "shape":["16"], "value_range":{"min":-4.0, "max":4.0}},
                {"kind":"buffer", "name":"y", "access":"out", "dtype":"f32", "shape":["16"]}]
        })).unwrap();
        let launch: LaunchBinding = serde_json::from_value(serde_json::json!({
            "entry":"run", "arg_map":["y", "x"], "target_sm":"sm_120a", "block":[32,1,1], "grid":["1","1","1"]
        })).unwrap();
        synthesize_cfg_numerics(
            &format!(
                r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry run(.param .u64 out_ptr, .param .u64 in_ptr) {{
    .reg .u64 %d<3>;
    .reg .b32 %r<12>;
    .reg .f32 %f<40>;
    .reg .pred %p<3>;
    .shared .align 16 .b8 scratch[128];
    ld.param.u64 %d0, [in_ptr];
    ld.param.u64 %d1, [out_ptr];
    {body}
    ret;
}}
"#
            ),
            &spec,
            &launch,
        )
    }

    #[test]
    fn rms_reduction_needs_epsilon_and_input_range() {
        let body = "ld.global.f32 %f0, [%d0];
            mul.f32 %f1, %f0, %f0;
            shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
            add.f32 %f3, %f1, %f2;
            fma.rn.f32 %f4, %f3, 0f3f000000, 0f358637bd;
            mov.u32 %r0, scratch;
            st.shared.f32 [%r0], %f4;
            bar.sync 0;
            ld.shared.f32 %f5, [%r0];
            rsqrt.approx.f32 %f6, %f5;
            mul.f32 %f7, %f0, %f6;
            st.global.f32 [%d1], %f7;";
        let mut s = fixture(body, "f32").unwrap();
        assert_eq!(check(&s), Ok(()));
        assert!(s.cert.smem_invariants[0].unwrap().lo.m > 0);
        s.buf_ranges[0].1 = None;
        assert!(check(&s).is_err());
        let no_eps = fixture(&body.replace("0f358637bd", "0f00000000"), "f32").unwrap();
        assert!(check(&no_eps).is_err());
    }

    #[test]
    fn float_guards_clip_just_the_compared_register() {
        let body = "ld.global.f32 %f0, [%d0];
            mov.f32 %f1, 0f3f800000;
            setp.lt.f32 %p0, %f0, %f1;
            @%p0 bra done;
            rcp.rn.f32 %f2, %f0;
            st.global.f32 [%d1], %f2;
        done:";
        let mut s = fixture(body, "f32").unwrap();
        assert_eq!(check(&s), Ok(()));
        assert!(matches!(
            s.prog.blocks[0].succs[1].1,
            EdgeGuard::RegGe { .. }
        ));
        s.prog.blocks[0].succs[1].1 = EdgeGuard::None;
        assert!(check(&s).is_err());
        let stale = body.replace("@%p0 bra", "mov.f32 %f0, 0f00000000; @%p0 bra");
        let s = fixture(&stale, "f32").unwrap();
        assert_eq!(s.prog.blocks[0].succs[1].1, EdgeGuard::None);
        assert!(check(&s).is_err());
        let predicated = "ld.global.f32 %f0, [%d0];
            setp.gt.f32 %p0, %f0, 0fbf800000;
            @!%p0 rcp.rn.f32 %f0, %f0;
            st.global.f32 [%d1], %f0;";
        let s = fixture(predicated, "f32").unwrap();
        assert!(matches!(
            s.prog.blocks[0].succs[0].1,
            EdgeGuard::RegLe { .. }
        ));
        assert_eq!(check(&s), Ok(()));
    }

    #[test]
    fn constant_trip_count_expands_but_symbolic_back_edges_need_closure() {
        let body = "ld.global.f32 %f0, [%d0];
            mov.u32 %r0, 0;
            mov.u32 %r1, 6;
        header:
            setp.lt.u32 %p0, %r0, %r1;
            @!%p0 bra done;
            cvt.rn.f32.u32 %f1, %r0;
            add.f32 %f0, %f0, %f1;
            add.u32 %r0, %r0, 2;
            bra header;
        done:
            st.global.f32 [%d1], %f0;";
        let s = fixture(body, "f32").unwrap();
        assert_eq!(check(&s), Ok(()));
        assert_eq!(
            s.prog
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| matches!(i, Inst::Add { .. }))
                .count(),
            3
        );
        let symbolic = body.replace("%r1, 6", "%r1, %tid.x");
        let s = fixture(&symbolic, "f32").unwrap();
        assert!(check(&s).is_err());
        let saturated = symbolic.replace("add.u32 %r0", "cvt.sat.f32.f32 %f0, %f0; add.u32 %r0");
        let s = fixture(&saturated, "f32").unwrap();
        assert!(s.prog.blocks[2].succs.iter().any(|&(s, _)| s == 1));
        assert_eq!(check(&s), Ok(()));
    }

    #[test]
    fn async_copy_zero_fill_and_matrix_fragments_share_a_checked_invariant() {
        for (dtype, matrix) in [
            ("bf16", "m16n8k16.row.col.f32.bf16.bf16.f32"),
            ("e4m3", "m16n8k32.row.col.f32.e4m3.e4m3.f32"),
        ] {
            let body = format!("mov.u32 %r0, scratch;
                mov.u32 %r1, %tid.x;
                and.b32 %r1, %r1, 16;
                cp.async.cg.shared.global [%r0], [%d0], 16, %r1;
                cp.async.commit_group;
                cp.async.wait_group 0;
                bar.sync 0;
                ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r2,%r3,%r4,%r5}}, [%r0];
                mov.f32 %f0, 0f00000000;
                mma.sync.aligned.{matrix} {{%f0,%f1,%f2,%f3}}, {{%r2,%r3,%r4,%r5}}, {{%r2,%r3}}, {{%f0,%f0,%f0,%f0}};
                st.global.v4.f32 [%d1], {{%f0,%f1,%f2,%f3}};");
            let mut s = fixture(&body, dtype).unwrap();
            assert_eq!(check(&s), Ok(()));
            assert_eq!(
                s.prog.blocks[0]
                    .insts
                    .iter()
                    .filter(|i| matches!(i, Inst::StoreShared { .. }))
                    .count(),
                2
            );
            s.cert.smem_invariants[0] = Some(Iv {
                lo: core_dy_zero(),
                hi: core_dy_zero(),
                allow_pos_inf: false,
                allow_neg_inf: false,
            });
            assert!(check(&s).is_err());
        }
    }

    #[test]
    fn matched_butterflies_prove_nonempty_mass_but_not_a_mismatched_sum() {
        let body = "mov.f32 %f0, 0fc0800000;
            mov.f32 %f1, 0f00000000;
            bra body;
        body:
            ld.global.v4.f32 {%f2,%f3,%f4,%f5}, [%d0];
            max.f32 %f6, %f2, %f3;
            max.f32 %f7, %f4, %f5;
            max.f32 %f8, %f6, %f7;
            shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff;
            max.f32 %f10, %f8, %f9;
            shfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff;
            max.f32 %f12, %f10, %f11;
            max.f32 %f13, %f0, %f12;
            sub.f32 %f14, %f0, %f13;
            ex2.approx.ftz.f32 %f15, %f14;
            sub.f32 %f16, %f2, %f13;
            ex2.approx.ftz.f32 %f17, %f16;
            sub.f32 %f18, %f3, %f13;
            ex2.approx.ftz.f32 %f19, %f18;
            sub.f32 %f20, %f4, %f13;
            ex2.approx.ftz.f32 %f21, %f20;
            sub.f32 %f22, %f5, %f13;
            ex2.approx.ftz.f32 %f23, %f22;
            add.f32 %f24, %f17, %f19;
            add.f32 %f25, %f21, %f23;
            add.f32 %f26, %f24, %f25;
            shfl.sync.bfly.b32 %f27, %f26, 2, 31, 0xffffffff;
            add.f32 %f28, %f26, %f27;
            shfl.sync.bfly.b32 %f29, %f28, 1, 31, 0xffffffff;
            add.f32 %f30, %f28, %f29;
            fma.rn.f32 %f1, %f1, %f15, %f30;
            rcp.rn.f32 %f31, %f1;
            st.global.f32 [%d1], %f31;
            mov.f32 %f0, %f13;";
        let run = |s: &str| {
            let mut lifted = fixture(s, "f32").unwrap();
            // Enlarge the score interval so individual weights may underflow.
            lifted.buf_ranges[0].1.as_mut().unwrap().hi = core_dy_from_int(512);
            check(&lifted)
        };
        assert_eq!(run(body), Ok(()));
        assert!(run(&body.replace("%f27, %f26, 2", "%f27, %f26, 4")).is_err());
        assert!(run(&body.replace("%f25, %f21, %f23", "%f25, %f21, %f21")).is_err());
        assert!(run(&body.replace("0fc0800000", "0f43800000")).is_err());
    }

    #[test]
    fn magic_integer_scale_preserves_the_actual_residual_exponential() {
        let body = "ld.global.f32 %f0, [%d0];
            fma.rn.f32 %f1, %f0, 0fbbbb989d, 0f3f000000;
            cvt.sat.f32.f32 %f2, %f1;
            fma.rm.f32 %f3, %f2, 0f437c0000, 0f4b400001;
            add.f32 %f4, %f3, 0fcb40007f;
            neg.f32 %f5, %f4;
            fma.rn.f32 %f6, %f0, 0fbfb8aa3b, %f5;
            mov.b32 %r0, %f3;
            shl.b32 %r1, %r0, 23;
            mov.b32 %f7, %r1;
            ex2.approx.ftz.f32 %f8, %f6;
            fma.rn.f32 %f9, %f8, %f7, 0f3f800000;
            rcp.rn.f32 %f10, %f9;
            st.global.f32 [%d1], %f10;";
        let s = fixture(body, "f32").unwrap();
        assert_eq!(check(&s), Ok(()));
        assert!(s.prog.blocks[0].insts.iter().any(|i| matches!(i, Inst::BitCastExp2Scale { min_exp, max_exp, .. } if *min_exp > -126 && *max_exp < 126)));
        assert!(fixture(&body.replace("0f4b400001", "0f4b400003"), "f32").is_err());
        let wide = body.replace(
            "fma.rn.f32 %f1,",
            "mul.f32 %f0, %f0, 0f47800000; fma.rn.f32 %f1,",
        );
        assert_eq!(check(&fixture(&wide, "f32").unwrap()), Ok(()));
    }

    #[test]
    fn packed_conversions_preserve_both_sources_and_parameter_mapping() {
        let body = "ld.global.b32 %r0, [%d0];
            mov.b32 {%r1, %r2}, %r0;
            cvt.f32.bf16 %f0, %r1;
            cvt.f32.bf16 %f1, %r2;
            cvt.rn.satfinite.e4m3x2.f32 %r3, %f0, %f1;
            cvt.rn.f16x2.e4m3x2 %r4, %r3;
            mov.b32 {%r5, %r6}, %r4;
            cvt.f32.f16 %f2, %r5;
            cvt.f32.f16 %f3, %r6;
            add.f32 %f4, %f2, %f3;
            st.global.f32 [%d1], %f4;";
        let s = fixture(body, "bf16").unwrap();
        assert_eq!(check(&s), Ok(()));
        assert!(matches!(
            s.prog.blocks[0].insts.first(),
            Some(Inst::LoadGlobal {
                buf_id: 0,
                dtype: Ty::BF16,
                ..
            })
        ));
        let bad = body.replace("st.global.f32 [%d1]", "st.global.f32 [%d0]");
        assert!(fixture(&bad, "bf16").is_err());
    }

    #[test]
    fn ambiguous_pointer_and_unsupported_operations_do_not_disappear() {
        let body = "mov.u32 %r0, %tid.x;
            setp.eq.u32 %p0, %r0, 0;
            @%p0 mov.u64 %d0, %d1;
            ld.global.f32 %f0, [%d0];";
        assert!(fixture(body, "f32").is_err());
        assert!(fixture("atom.global.add.f32 %f0, [%d1], 0f3f800000;", "f32").is_err());
        let s = fixture("mov.f32 %f0, 0f7f800000;", "f32").unwrap();
        assert!(check(&s).is_err());
    }

    // BEGIN and END delimit synthesis + certified replay for an external wall-clock driver.
    // File loading and JSON decoding are deliberately outside those markers.
    #[test]
    fn external_corpus() {
        let Some(dir) = std::env::var_os("VK_EXTERNAL_CORPUS_DIR") else {
            return;
        };
        let dir = std::path::Path::new(&dir);
        let load = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&load("manifest.json")).unwrap();
        let kernels = manifest["kernels"].as_array().unwrap();
        let mut passed = 0;
        let mut checked = 0;
        for item in kernels {
            let symbol = item["symbol"].as_str().unwrap();
            let ptx = load(&format!("{symbol}.ptx"));
            let spec: OpSpec = serde_json::from_str(&load(&format!("{symbol}.spec.json"))).unwrap();
            let launch: LaunchBinding =
                serde_json::from_str(&load(&format!("{symbol}.launch.json"))).unwrap();
            let arch = launch.parsed_target_arch().unwrap();
            eprintln!("BEGIN {symbol}");
            match synthesize_cfg_numerics(&ptx, &spec, &launch) {
                Err(e) => eprintln!("END {symbol} LIFT {e}"),
                Ok(s) => {
                    checked += 1;
                    match check_cfg_numerics_cert(
                        arch,
                        spec.numerics.require_finite,
                        &s.buf_ranges,
                        &s.prog,
                        &s.cert,
                    ) {
                        Ok(()) => {
                            passed += 1;
                            eprintln!("END {symbol} PASS");
                        }
                        Err(e) => eprintln!("END {symbol} REJECT {e:?}"),
                    }
                }
            }
        }
        eprintln!("{passed}/{} PASS, {checked} checked", kernels.len());
        assert_eq!(checked, kernels.len());
        assert_eq!(passed, kernels.len());
        assert!(!kernels.is_empty());
    }
}
