//! Symbolic register execution over normalized PTX. Packed registers retain the
//! low-to-high element order, including the reversed operands of packed cvt.
mod matrix;
mod selection;
use super::*;
use ptx::abi::{ResolvedParamTarget, resolve_entry_params};
use verikernel_certified::func_dag::{LargeTopKCert, SpecializedCert};
use verikernel_spec_model::CmpOp;

pub(super) struct Store {
    pub buffer: u32,
    pub site: u32,
    pub index: Index,
    pub value: X,
    pub guards: Vec<(X, bool)>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Space {
    Global(u32),
    Shared(String),
}
#[derive(Clone, Debug, PartialEq)]
enum Reg {
    Data(Vec<X>),
    Ptr(Space, Index),
    Swizzled(String, Index, Index),
    Tile(matrix::Tile),
    Pred(X, bool),
    Shuffle(Box<Reg>, u32),
    Partial(B, X, Vec<u32>),
}
impl Reg {
    fn value(x: X) -> Self {
        Self::Data(vec![x])
    }
    fn scalar(&self) -> Result<X, String> {
        if let Self::Data(xs) = self
            && let [x] = xs.as_slice()
        {
            Ok(x.clone())
        } else {
            if let Self::Partial(op, body, steps) = self {
                return subgroup(*op, body, steps);
            }
            Err("expected scalar register".into())
        }
    }
    fn offset(&self) -> Result<Index, String> {
        Ok(self.scalar()?.index()?.clone())
    }
    fn add(self, y: Self) -> Result<Self, String> {
        match (self, y) {
            (Self::Ptr(space, a), b) | (b, Self::Ptr(space, a)) => {
                Ok(Self::Ptr(space, a.add(&b.offset()?)?))
            }
            (x, y) => Ok(Self::value(idx(x.offset()?.add(&y.offset()?)?))),
        }
    }
    fn pred(&self) -> Result<(X, bool), String> {
        if let Self::Pred(x, neg) = self {
            Ok((x.clone(), *neg))
        } else {
            Err("missing predicate".into())
        }
    }
}

type Registers = BTreeMap<String, Reg>;
struct Frame {
    end: usize,
    condition: X,
    inverted: bool,
    before: Registers,
}
type Shared = BTreeMap<(String, Index), Vec<X>>;
struct State<'a> {
    spec: &'a OpSpec,
    launch: &'a LaunchBinding,
    regs: Registers,
    params: Registers,
    frames: Vec<Frame>,
    pending: Shared,
    shared: Shared,
    matrix: bool,
    unclamped: Vec<X>,
    split_log: bool,
    copies: Shared,
    groups: std::collections::VecDeque<Shared>,
    stores: Vec<Store>,
    // Shared region -> selected tensor and row width. The wire number
    // alone cannot distinguish an output written to a different batch row.
    sorted: BTreeMap<String, (u32, u32)>,
}

pub(super) fn stores(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
    specialized: &mut Vec<SpecializedCert>,
) -> Result<Vec<Store>, String> {
    let mut params = Registers::new();
    for p in resolve_entry_params(entry, spec, launch).map_err(|e| e.to_string())? {
        let value = match p.target {
            ResolvedParamTarget::SpecParam { spec_idx } => match &spec.params[spec_idx] {
                ParamSpec::Buffer { .. } => {
                    Reg::Ptr(Space::Global(spec_idx as u32), Index::default())
                }
                ParamSpec::Scalar {
                    binds_dim: Some(d), ..
                } => Reg::value(idx(dimension(spec, d)?)),
                _ => Reg::value(idx(Index::var(PARAM + spec_idx as u32, 0))),
            },
            ResolvedParamTarget::ZeroConst => Reg::value(lit(0.0)),
            _ => return Err("unsupported auxiliary parameter binding".into()),
        };
        params.insert(p.ptx_name, value);
    }
    let mut regs = Registers::new();
    for decl in &entry.shared {
        regs.insert(
            decl.name.clone(),
            Reg::Ptr(Space::Shared(decl.name.clone()), Index::default()),
        );
    }
    let warp = entry
        .stmts
        .iter()
        .any(|s| matches!(s,PtxStmt::Inst(inst) if inst.opcode=="shfl" || inst.opcode=="mma"));
    if warp && (!launch.block[0].is_multiple_of(32) || launch.block_threads() != launch.block[0]) {
        return Err("collective requires complete one-dimensional warps".into());
    }
    for (i, axis) in ["x", "y", "z"].into_iter().enumerate() {
        let size = dimension(spec, &launch.grid[i])?.constant().unwrap_or(0);
        let block = Index::var(i as u32, size);
        let n = i64::from(launch.block[i]);
        let tid = if i == 0 && warp {
            Index::var(WARP, n / 32)
                .scale(32)?
                .add(&Index::var(LANE, 32))?
        } else {
            Index::var([LANE, 5, 6][i], n)
        };
        if i == 0 {
            regs.insert("%laneid".into(), Reg::value(idx(tid.split(32)?.1)));
        }
        regs.insert(format!("%ctaid.{axis}"), Reg::value(idx(block)));
        regs.insert(format!("%tid.{axis}"), Reg::value(idx(tid)));
        regs.insert(format!("%ntid.{axis}"), Reg::value(idx(Index::num(n))));
    }
    let mut state = State {
        spec,
        launch,
        regs,
        params,
        frames: vec![],
        unclamped: vec![],
        split_log: spec.math.iter().any(|op| {
            matches!(op, MathOp::Pointwise {func:PointwiseOp::Scale, const_f64:Some(v), ..}
                if *v==std::f64::consts::LN_2)
        }),
        matrix: entry
            .stmts
            .iter()
            .any(|s| matches!(s,PtxStmt::Inst(i) if i.opcode=="ldmatrix")),
        copies: Shared::new(),
        groups: std::collections::VecDeque::new(),
        pending: BTreeMap::new(),
        shared: BTreeMap::new(),
        stores: vec![],
        sorted: BTreeMap::new(),
    };
    let labels = entry
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            if let PtxStmt::Label { name, .. } = s {
                Some((name, i))
            } else {
                None
            }
        })
        .collect::<BTreeMap<_, _>>();
    let mut pc = 0;
    let mut jumps = 0;
    while let Some(stmt) = entry.stmts.get(pc) {
        while state.frames.last().is_some_and(|f| f.end == pc) {
            state.merge()?;
        }
        if matches!(stmt, PtxStmt::Label { .. })
            && matches!(entry.stmts.get(pc+1),Some(PtxStmt::Inst(i)) if i.full_mnemonic()=="setp.lt.u32")
            && !state.stores.is_empty()
            && specialized.is_empty()
            && let Some(MathOp::TopK {
                out_indices: Some(_),
                input,
                k,
                ..
            }) = spec
                .math
                .iter()
                .find(|op| matches!(op, MathOp::TopK { .. }))
            && state.frames.iter().all(|f| f.end > pc)
        {
            let k = u32::try_from(dimension(spec, k)?.fixed()?)
                .map_err(|_| "invalid selection size")?;
            if k != 1
                || jumps > 0
                    && matches!(entry.stmts.get(pc+3),Some(PtxStmt::Inst(i)) if i.opcode=="add" && matches!(i.operands.last(),Some(Operand::Reg(r)) if state.reg(r)==state.reg("%tid.x")))
            {
                let cert = state.scan_selection(entry, &mut pc, input, k)?;
                specialized.push(SpecializedCert::LargeTopK(cert));
                continue;
            }
        }
        pc += 1;
        let PtxStmt::Inst(inst) = stmt else {
            continue;
        };
        let guard = if let Some(g) = &inst.guard {
            let (x, n) = state.reg(&g.pred_reg)?.pred()?;
            Some((x, n ^ g.negated))
        } else {
            None
        };
        if inst.opcode == "bra" {
            let [Operand::Ident(label)] = inst.operands.as_slice() else {
                return Err("invalid branch target".into());
            };
            let target = *labels.get(label).ok_or("unknown branch label")?;
            if let Some((x, neg)) = guard {
                if let Some(k) = x.number() {
                    if (k == 0.0) ^ neg {
                        continue;
                    }
                } else {
                    if target < pc || state.frames.last().is_some_and(|f| target > f.end) {
                        return Err("dynamic loop or crossing branch".into());
                    }
                    state.frames.push(Frame {
                        end: target,
                        condition: x,
                        inverted: !neg,
                        before: state.regs.clone(),
                    });
                    continue;
                }
            }
            if target < pc {
                jumps += 1;
                if jumps > 128 {
                    return Err("counted loop unroll limit".into());
                }
            }
            if let Some(f) = state.frames.last_mut()
                && target > f.end
            {
                if f.end != pc {
                    return Err("unstructured branch".into());
                }
                // Evaluate the alternative from the pre-branch register state,
                // then join the two reaching definitions at the common label.
                std::mem::swap(&mut state.regs, &mut f.before);
                f.inverted = !f.inverted;
                f.end = target;
                continue;
            }
            pc = target;
            continue;
        }
        if inst.opcode == "ret" {
            if guard.is_some() || !state.frames.is_empty() || pc != entry.stmts.len() {
                return Err("early or guarded return".into());
            }
            break;
        }
        if let Some((x, neg)) = guard {
            if let Some(k) = x.number() {
                if (k == 0.0) ^ neg {
                    continue;
                }
            } else {
                state.frames.push(Frame {
                    end: pc,
                    condition: x,
                    inverted: neg,
                    before: state.regs.clone(),
                });
            }
        }
        if inst.opcode == "bar"
            && matches!(entry.stmts.get(pc),Some(PtxStmt::Inst(i)) if i.opcode=="shr")
            && let Some(MathOp::TopK {
                out_indices: Some(_),
                k,
                ..
            }) = spec
                .math
                .iter()
                .find(|op| matches!(op, MathOp::TopK { .. }))
            && state.sorted.is_empty()
        {
            if inst.full_mnemonic() != "bar.sync"
                || inst.operands != [Operand::ImmInt(0)]
                || inst.guard.is_some()
            {
                return Err("invalid initial selection barrier".into());
            }
            let size =
                u32::try_from(dimension(spec, k)?.fixed()?).map_err(|_| "invalid TopK extent")?;
            let cert = state.bitonic(entry, &mut pc, size)?;
            specialized.push(SpecializedCert::LargeTopK(cert));
            continue;
        }
        state
            .step(inst)
            .map_err(|e| format!("ptx:{} {}: {e}", inst.line, inst.full_mnemonic()))?;
    }
    Ok(state.stores)
}

fn choose(c: &X, inverted: bool, a: X, b: X) -> X {
    let (a, b) = if inverted { (b, a) } else { (a, b) };
    if a.number() == Some(1.0) && b.number() == Some(0.0) {
        return c.clone();
    }
    if let Node::Binary(B::Mul, x, y) = &**c {
        return select(x.clone(), select(y.clone(), a, b.clone()), b);
    }
    select(c.clone(), a.under(c, false), b.under(c, true))
}

impl State<'_> {
    fn reg(&self, name: &str) -> Result<&Reg, String> {
        self.regs
            .get(name)
            .ok_or_else(|| format!("unbound register {name}"))
    }
    fn read(&self, x: &Operand) -> Result<Reg, String> {
        match x {
            Operand::Reg(r) | Operand::Ident(r) => self.reg(r).cloned(),
            Operand::ImmInt(n) => Ok(Reg::value(idx(Index::num(*n)))),
            Operand::ImmF32Bits(bits) => Ok(Reg::value(lit(f64::from(f32::from_bits(*bits))))),
            Operand::ImmF64Bits(bits) => Ok(Reg::value(lit(f64::from_bits(*bits)))),
            Operand::Tuple(xs) => {
                let mut parts = vec![];
                for x in xs {
                    let Reg::Data(v) = self.read(x)? else {
                        return Err("non-data tuple".into());
                    };
                    parts.extend(v);
                }
                Ok(Reg::Data(parts))
            }
            _ => Err(format!("unsupported source {x}")),
        }
    }
    fn write(&mut self, d: &Operand, v: Reg) -> Result<(), String> {
        match d {
            Operand::Reg(r) => {
                self.regs.insert(r.clone(), v);
            }
            Operand::Tuple(ds) if !ds.is_empty() => {
                let Reg::Data(vs) = v else {
                    return Err("non-data vector".into());
                };
                if vs.is_empty() || !vs.len().is_multiple_of(ds.len()) {
                    return Err("packed width mismatch".into());
                }
                for (dst, v) in ds.iter().zip(vs.chunks(vs.len() / ds.len())) {
                    self.write(dst, Reg::Data(v.to_vec()))?;
                }
            }
            Operand::Discard => (),
            _ => return Err("invalid destination".into()),
        }
        Ok(())
    }
    fn merge(&mut self) -> Result<(), String> {
        let Frame {
            condition,
            inverted,
            mut before,
            ..
        } = self.frames.pop().ok_or("missing branch frame")?;
        before.retain(|r, _| self.regs.contains_key(r));
        for (r, old) in &mut before {
            let new = &self.regs[r];
            if old == new {
                continue;
            }
            match (old, new) {
                (Reg::Data(a), Reg::Data(b)) if a.len() == b.len() => {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = choose(&condition, inverted, y.clone(), x.clone());
                    }
                }
                _ => return Err(format!("non-scalar branch merge {r}")),
            }
        }
        self.regs = before;
        Ok(())
    }
    fn address(&self, x: &Operand) -> Result<(Space, Index), String> {
        let Operand::Mem { base, offset } = x else {
            return Err("expected memory operand".into());
        };
        let Reg::Ptr(space, index) = self.reg(base)? else {
            return Err("missing pointer provenance".into());
        };
        Ok((space.clone(), index.plus(*offset)?))
    }
    fn elements(&self, id: u32, offset: Index, bytes: i64) -> Result<(Index, i64), String> {
        let ParamSpec::Buffer { dtype, .. } = self.spec.params[id as usize] else {
            return Err("scalar buffer access".into());
        };
        let width = i64::from(dtype.elem_bytes());
        let (index, rem) = offset.split(width)?;
        if rem.constant() != Some(0) || bytes % width != 0 {
            return Err("partial or misaligned tensor element".into());
        }
        Ok((index, bytes / width))
    }
    fn load(&self, addr: &Operand, bytes: i64) -> Result<Vec<X>, String> {
        match self.address(addr)? {
            (Space::Global(id), offset) => {
                let (index, n) = self.elements(id, offset, bytes)?;
                (0..n)
                    .map(|i| Ok(idx(Index::load(id, index.plus(i)?))))
                    .collect()
            }
            (Space::Shared(s), offset) => {
                if let Some(&(id, k)) = self.sorted.get(&s) {
                    let (rank, rem) = offset.split(4)?;
                    if bytes != 4 || rem.constant() != Some(0) {
                        return Err("invalid selected wire address".into());
                    }
                    let base = self.reg("%ctaid.x")?.offset()?.scale(i64::from(k))?;
                    return Ok(vec![idx(Index::load(id, base.add(&rank)?))]);
                }
                if let Some(data) = self.shared.get(&(s.clone(), offset.clone())) {
                    return Ok(data.clone());
                }
                // One scalar per thread, read back through a different lane map.
                let size = i64::from(self.launch.block_threads());
                let source = Index::var(LANE, size).scale(bytes)?;
                let (lane, rem) = offset.split(bytes)?;
                if rem.constant() == Some(0)
                    && lane.bounds().is_some_and(|(a, b)| a >= 0 && b < size)
                    && let Some(data) = self.shared.get(&(s, source))
                    && data.len() == 1
                {
                    return Ok(vec![data[0].bind(LANE, &lane)?]);
                }
                Err("no matching shared producer before barrier".into())
            }
        }
    }
    fn store(
        &mut self,
        addr: &Operand,
        values: Vec<X>,
        bytes: i64,
        site: u32,
    ) -> Result<(), String> {
        match self.address(addr)? {
            (Space::Global(id), offset) => {
                if !self.unclamped.iter().all(|guard| {
                    self.frames
                        .iter()
                        .any(|f| !f.inverted && &f.condition == guard)
                }) {
                    return Err("clamped address not dominated by in-bounds store guard".into());
                }
                let (index, n) = self.elements(id, offset, bytes)?;
                if values.len() != n as usize {
                    return Err("store element count mismatch".into());
                }
                for (i, mut value) in values.into_iter().enumerate() {
                    let mut index = index.plus(i as i64)?;
                    for f in &self.frames {
                        value = value.under(&f.condition, f.inverted);
                        if let Node::Unary(U::Cmp(1), diff) = &*f.condition
                            && !f.inverted
                            && let Node::Binary(B::Sub, a, b) = &**diff
                            && a.index().ok() == Some(&self.reg("%tid.x")?.offset()?)
                            && let Some(k @ 1..=32) = b.index().ok().and_then(Index::constant)
                        {
                            index = index
                                .bind(WARP, &Index::default())?
                                .bind(LANE, &Index::var(LANE, k))?;
                            value = value
                                .bind(WARP, &Index::default())?
                                .bind(LANE, &Index::var(LANE, k))?;
                        }
                        if let Some((v, k)) = refinement(f) {
                            index = index.bind(v, &k)?;
                            value = value.bind(v, &k)?;
                        }
                    }
                    self.stores.push(Store {
                        buffer: id,
                        site,
                        index,
                        value,
                        guards: self
                            .frames
                            .iter()
                            .map(|f| (f.condition.clone(), f.inverted))
                            .collect(),
                    });
                }
            }
            (Space::Shared(s), offset) => {
                if !self.unclamped.is_empty() {
                    return Err("cross-thread use of clamped address".into());
                }
                let warp = matches!(offset.single(), Some(Term::Var(WARP, _)))
                    || offset.bind(WARP, &Index::num(0))? != offset;
                let count = if warp {
                    self.launch.block_threads() / 32
                } else {
                    1
                };
                for w in 0..count {
                    let k = Index::num(i64::from(w));
                    let key = if warp {
                        offset.bind(WARP, &k)?
                    } else {
                        offset.clone()
                    };
                    let data = if warp {
                        values
                            .iter()
                            .map(|x| x.bind(WARP, &k))
                            .collect::<Result<Vec<_>, _>>()?
                    } else {
                        values.clone()
                    };
                    if self.pending.insert((s.clone(), key), data).is_some() {
                        return Err("ambiguous shared producer".into());
                    }
                }
            }
        }
        Ok(())
    }
    fn step(&mut self, i: &PtxInst) -> Result<(), String> {
        let op = i.opcode.as_str();
        let [dst, args @ ..] = i.operands.as_slice() else {
            if op == "cp" && i.has_modifier("async") && i.has_modifier("commit_group") {
                self.groups.push_back(std::mem::take(&mut self.copies));
                return Ok(());
            }
            return Err("missing operands".into());
        };
        let read = |j: usize| self.read(args.get(j).ok_or("missing source")?);
        let value = |j: usize| read(j)?.scalar();
        let result = match (op, args) {
            ("ld", [Operand::Mem { base, offset: 0 }]) if i.has_modifier("param") => {
                self.params.get(base).cloned().ok_or("unbound parameter")?
            }
            ("ld", [addr]) => Reg::Data(self.load(addr, width(i)?)?),
            ("st", [_]) => {
                let Reg::Data(v) = read(0)? else {
                    return Err("invalid store value".into());
                };
                return self.store(dst, v, width(i)?, i.site_id);
            }
            ("bar", []) if i.has_modifier("sync") => {
                self.shared.append(&mut self.pending);
                return Ok(());
            }
            ("cp", [addr, Operand::ImmInt(bytes), rest @ ..])
                if i.has_modifier("async") && i.has_modifier("cg") =>
            {
                if !matches!(*bytes, 4 | 8 | 16) || rest.len() > 1 {
                    return Err("asynchronous copy width".into());
                }
                let mut data = self.load(addr, *bytes)?;
                if !rest.is_empty() {
                    let size = value(2)?;
                    if let Node::Select(guard, full, empty) = &*size
                        && full.number() == Some(*bytes as f64)
                        && empty.number() == Some(0.0)
                    {
                        for x in &mut data {
                            *x = select(guard.clone(), x.clone(), lit(0.0));
                        }
                    } else if size.number() != Some(*bytes as f64) {
                        return Err("partial asynchronous copy".into());
                    }
                }
                return self.copy(dst, &data);
            }
            ("cp", []) if i.has_modifier("async") && i.has_modifier("wait_group") => {
                let Operand::ImmInt(n @ 0..=7) = dst else {
                    return Err("invalid async wait".into());
                };
                while self.groups.len() > *n as usize {
                    let completed = self.groups.pop_front().ok_or("missing async group")?;
                    for (key, row) in completed {
                        if self.pending.insert(key, row).is_some() {
                            return Err("overlapping shared producers".into());
                        }
                    }
                }
                return Ok(());
            }
            ("xor", [_, _]) if self.matrix => {
                let Reg::Ptr(Space::Shared(s), base) = read(0)? else {
                    return Err("unsupported xor source".into());
                };
                Reg::Swizzled(s, base, read(1)?.offset()?)
            }
            ("ldmatrix", [addr]) => return self.ldmatrix(i, dst, addr),
            ("mma", _) => self.mma(i)?,
            ("mov" | "cvta", [_]) => read(0)?,
            ("cvt", _) => match i.full_mnemonic().as_str() {
                "cvt.f32.bf16"
                | "cvt.f32.f16"
                | "cvt.u64.u32"
                | "cvt.u32.u64"
                | "cvt.rn.f32.u32"
                | "cvt.rn.f16x2.e4m3x2" => read(0)?,
                "cvt.rn.bf16.f32" => Reg::value(cast(self.spec, 16, value(0)?)),
                "cvt.rn.f16.f32" => Reg::value(cast(self.spec, 17, value(0)?)),
                "cvt.rn.bf16x2.f32" | "cvt.rn.satfinite.e4m3x2.f32" => {
                    let tag = if i.has_modifier("bf16x2") { 16 } else { 8 };
                    Reg::Data(vec![
                        cast(self.spec, tag, value(1)?),
                        cast(self.spec, tag, value(0)?),
                    ])
                }
                "cvt.sat.f32.f32" => Reg::value(Rc::new(Node::Saturate(value(0)?))),
                "cvt.rni.s32.f32" => {
                    let x = value(0)?;
                    Reg::value(if x.integral(self.spec) {
                        x
                    } else {
                        un(U::Cast(33), x)
                    })
                }
                _ => return Err("unsupported conversion".into()),
            },
            (
                "shfl",
                [
                    _,
                    Operand::ImmInt(delta),
                    Operand::ImmInt(31),
                    Operand::ImmInt(4294967295 | -1),
                ],
            ) if i.has_modifier("bfly") && matches!(*delta, 1 | 2 | 4 | 8 | 16) => {
                for guard in &self.unclamped {
                    for lane in 0..32 {
                        if guard.bind(LANE, &Index::num(lane))?
                            != guard.bind(LANE, &Index::num(lane ^ delta))?
                        {
                            return Err("clamp differs across shuffle partners".into());
                        }
                    }
                }
                Reg::Shuffle(Box::new(read(0)?), *delta as u32)
            }
            ("setp", [_, _]) => predicate(
                i.parse_setp_cmp().ok_or("comparison kind")?,
                value(0)?,
                value(1)?,
            ),
            ("and", [_, _]) if i.has_modifier("pred") => {
                let (a, n) = read(0)?.pred()?;
                let (b, m) = read(1)?.pred()?;
                if n || m {
                    return Err("negated predicate conjunction".into());
                }
                Reg::Pred(bin(B::Mul, a, b), false)
            }
            ("selp", [_, _, _]) => {
                let (c, n) = read(2)?.pred()?;
                Reg::value(choose(&c, n, value(0)?, value(1)?))
            }
            ("add" | "max" | "min", [_, _]) if matches!(read(1)?, Reg::Shuffle(..)) => {
                let mut result = butterfly(op, read(0)?, read(1)?)?;
                if let Reg::Data(xs) = &result
                    && xs.len() == 1
                    && self
                        .spec
                        .math
                        .iter()
                        .any(|o| matches!(o, MathOp::TopK { .. }))
                {
                    for (i, node) in self.spec.math.iter().enumerate() {
                        if let MathOp::Reduce { kind, .. } = node
                            && matches!(
                                (kind, op),
                                (ReduceKind::Max, "max") | (ReduceKind::Sum, "add")
                            )
                        {
                            let id = PARAM + (self.spec.params.len() + i) as u32;
                            let operation = if op == "max" { B::Max } else { B::Add };
                            if let Some(fold) = fold::flat_reduction(&xs[0], operation, id) {
                                result = Reg::value(fold);
                            }
                            break;
                        }
                    }
                }
                result
            }
            (_, _) if i.has_modifier("f32") => {
                let x = value(0)?;
                Reg::value(match op {
                    "fma" | "mad" => fma(
                        x,
                        value(1)?,
                        value(2)?,
                        i.has_modifier("rm"),
                        self.split_log,
                    ),
                    "add" => bin(B::Add, x, value(1)?),
                    "sub" => bin(B::Sub, x, value(1)?),
                    "mul" => product(x, value(1)?, self.split_log),
                    "div" => bin(B::Div, x, value(1)?),
                    "max" => {
                        let y = value(1)?;
                        // A masked reduction can seed its max with the mask
                        // value only if the declared input interval dominates it.
                        if let Some(seed) = x.number()
                            && let Node::Select(_, a, b) = &*y
                            && b.number() == Some(seed)
                            && let Some(Term::Load(id, _)) = a.index().ok().and_then(Index::single)
                            && let Some(ParamSpec::Buffer {
                                value_range: Some(range),
                                ..
                            }) = self.spec.params.get(*id as usize)
                            && range.min >= seed
                        {
                            y
                        } else {
                            bin(B::Max, x, y)
                        }
                    }
                    "min" => bin(B::Min, x, value(1)?),
                    "neg" => un(U::Neg, x),
                    "abs" => un(U::Abs, x),
                    "rsqrt" => un(U::Rsqrt, x),
                    "sqrt" => un(U::Sqrt, x),
                    "sin" => un(U::Sin, x),
                    "cos" => un(U::Cos, x),
                    "tanh" => un(U::OpaqueAbsBounded(0), x),
                    "rcp" => bin(B::Div, lit(1.0), x),
                    "ex2" => exp2(x),
                    "lg2" => Rc::new(Node::Log2(x)),
                    _ => return Err("unsupported floating-point operation".into()),
                })
            }
            ("min", [_, _])
                if i.has_modifier("u32")
                    && !self.matrix
                    && self.shared.is_empty()
                    && self.pending.is_empty() =>
            {
                // Lift min(rank, limit - 1) only on paths where the store
                // and every contributing shuffle partner satisfy rank < limit.
                let rank = value(0)?;
                let limit = read(1)?.offset()?.plus(1)?;
                self.unclamped.push(cmp(1, rank.clone(), idx(limit)));
                Reg::value(rank)
            }
            ("add", [_, _]) => read(0)?.add(read(1)?)?,
            ("sub", [_, _]) => read(0)?.add(Reg::value(idx(read(1)?.offset()?.scale(-1)?)))?,
            ("mul" | "mad", _) => {
                let prod = Reg::value(idx(read(0)?.offset()?.mul(&read(1)?.offset()?)?));
                if op == "mad" {
                    prod.add(read(2)?)?
                } else {
                    prod
                }
            }
            ("shl", [_, Operand::ImmInt(23)]) if value(0)?.index().is_err() => {
                Reg::value(Rc::new(Node::ShiftBits(value(0)?)))
            }
            ("shr" | "shl" | "and", [_, _]) => {
                let k = read(1)?.offset()?.fixed()?;
                let x = read(0)?.offset()?;
                Reg::value(idx(match op {
                    "and" if k >= 0 && x.constant().is_some() => Index::num(x.fixed()? & k),
                    "and" if k >= 0 && (k as u64 + 1).is_power_of_two() && k < i64::MAX => {
                        x.split(k + 1)?.1
                    }
                    "shr" if (0..=62).contains(&k) => x.split(1 << k)?.0,
                    "shl" if (0..=62).contains(&k) => x.scale(1 << k)?,
                    _ => return Err("non-affine bit manipulation".into()),
                }))
            }
            _ => return Err("unsupported instruction".into()),
        };
        self.write(dst, result)
    }
}

fn width(i: &PtxInst) -> Result<i64, String> {
    let size = match i.modifiers.last().map(String::as_str) {
        Some("b8" | "u8" | "s8") => 1,
        Some("b16" | "u16" | "s16" | "f16" | "bf16") => 2,
        Some("b32" | "u32" | "s32" | "f32") => 4,
        Some("b64" | "u64" | "s64" | "f64") => 8,
        _ => return Err("unsupported memory width".into()),
    };
    Ok(size
        * if i.has_modifier("v4") {
            4
        } else if i.has_modifier("v2") {
            2
        } else {
            1
        })
}

fn predicate(op: CmpOp, x: X, y: X) -> Reg {
    use CmpOp::*;
    if let (Some(a), Some(b)) = (x.number(), y.number()) {
        let test = match op {
            Eq => a == b,
            Ne => a != b,
            Lt => a < b,
            Le => a <= b,
            Gt => a > b,
            Ge => a >= b,
        };
        return Reg::Pred(lit(f64::from(test)), false);
    }
    match op {
        Ne if y.number() == Some(0.0) => Reg::Pred(x, false),
        Eq | Ne => Reg::Pred(cmp(0, x, y), op == Ne),
        Lt | Le => Reg::Pred(cmp(if op == Lt { 1 } else { 2 }, x, y), false),
        Ge if y.number().is_some()
            || matches!(
                y.index().ok().and_then(Index::single),
                Some(Term::Quot(..) | Term::Var(..))
            ) =>
        {
            Reg::Pred(cmp(1, x, y), true)
        }
        Ge => Reg::Pred(cmp(2, y, x), false),
        Gt => Reg::Pred(cmp(1, y, x), false),
    }
}
fn refinement(frame: &Frame) -> Option<(u32, Index)> {
    if frame.inverted {
        if let Node::Idx(i) = &*frame.condition
            && let Some(Term::Var(id, _)) = i.single()
        {
            return Some((*id, Index::num(0)));
        }
        return None;
    }
    let Node::Unary(U::Cmp(op), difference) = &*frame.condition else {
        return None;
    };
    let (x, k) = match &**difference {
        Node::Binary(B::Sub, x, y) => (x, y.index().ok()?.constant()?),
        _ => (difference, 0),
    };
    if *op == 0
        && let Some(Term::Quot(a, d)) = x.index().ok()?.single()
        && let Some(Term::Var(id, _)) = a.single()
    {
        return Some((*id, Index::var(*id, *d).plus(k.checked_mul(*d)?).ok()?));
    }
    let Term::Var(id, n) = x.index().ok()?.single()? else {
        return None;
    };
    match *op {
        0 => Some((*id, Index::num(k))),
        1 if k > 0 && (*n == 0 || k < *n) => Some((*id, Index::var(*id, k))),
        _ => None,
    }
}

fn butterfly(op: &str, src: Reg, shuffled: Reg) -> Result<Reg, String> {
    let Reg::Shuffle(base, delta) = shuffled else {
        return Err("shuffle source".into());
    };
    if *base != src {
        return Err("shuffle and reduction sources differ".into());
    }
    let op = match op {
        "max" => B::Max,
        "min" => B::Min,
        _ => B::Add,
    };
    let (body, mut steps) = match src {
        Reg::Partial(kind, x, steps) if kind == op => (x, steps),
        _ => (src.scalar()?, vec![]),
    };
    if steps.contains(&delta) {
        return Err("duplicate butterfly step".into());
    }
    steps.push(delta);
    if steps.len() < 5 {
        return Ok(Reg::Partial(op, body, steps));
    }
    Ok(Reg::value(subgroup(op, &body, &steps)?))
}
fn subgroup(op: B, body: &X, steps: &[u32]) -> Result<X, String> {
    let size = 1i64 << steps.len();
    if steps.iter().any(|&d| i64::from(d) >= size) {
        return Err("noncontiguous shuffle subgroup".into());
    }
    // The independent XOR bits enumerate the full warp from every starting
    // lane. Pick the lane-zero ordering for the commutative scalar projection.
    fn tree(op: B, x: &X, steps: &[u32], lane: u32, base: &Index) -> Result<X, String> {
        if let Some((d, rest)) = steps.split_last() {
            Ok(bin(
                op,
                tree(op, x, rest, lane, base)?,
                tree(op, x, rest, lane ^ d, base)?,
            ))
        } else {
            x.bind(LANE, &base.plus(lane.into())?)
        }
    }
    let base = Index::var(LANE, 32).split(size)?.0.scale(size)?;
    if size < 32 {
        // The contiguous set of XOR bits visits every member of the subgroup
        // exactly once. Project the commutative fold in increasing lane order.
        let mut value = body.bind(LANE, &base)?;
        for lane in 1..size {
            value = bin(op, value, body.bind(LANE, &base.plus(lane)?)?);
        }
        return Ok(value);
    }
    tree(op, body, steps, 0, &base)
}

fn exp2(x: X) -> X {
    if let Node::Binary(B::Mul, a, k) = &*x {
        if k.number() == Some(f64::from(std::f32::consts::LOG2_E)) {
            return un(U::Exp, a.clone());
        }
        if k.number() == Some(-f64::from(std::f32::consts::LOG2_E)) {
            return un(U::Exp, un(U::Neg, a.clone()));
        }
    }
    un(U::Exp2, x)
}
fn product(x: X, y: X, split_log: bool) -> X {
    if let Node::Log2(a) = &*x
        && y.number() == Some(f64::from(std::f32::consts::LN_2))
    {
        return un(U::Log, a.clone());
    }
    if let Some(z) = range_reduced(&x, &y, split_log) {
        return z;
    }
    bin(B::Mul, x, y)
}
fn fma(x: X, y: X, z: X, down: bool, split_log: bool) -> X {
    if down {
        return Rc::new(Node::Binary(B::Add, bin(B::Mul, x, y), z));
    }
    if let Node::Unary(U::Neg, a) = &*x {
        return bin(B::Sub, z, bin(B::Mul, a.clone(), y));
    }
    let xy = product(x, y, split_log);
    if matches!(&*xy, Node::Unary(U::Exp, _)) || matches!(&*z, Node::Literal(_)) {
        bin(B::Add, xy, z)
    } else {
        bin(B::Add, z, xy)
    }
}

/// Recognize the complete split-log2(e) dataflow, including the common rounded
/// exponent reused by the bit shift. This is an ideal-real lifting convention,
/// not a claim that the floating-point instructions are exact.
fn range_reduced(exp: &X, scale: &X, split_log: bool) -> Option<X> {
    let Node::Unary(U::Exp2, r) = &**exp else {
        return None;
    };
    let Node::ShiftBits(q) = &**scale else {
        return None;
    };
    let Node::Binary(B::Add, hi, lo) = &**r else {
        return None;
    };
    let Node::Binary(B::Add, minus, main) = &**hi else {
        return None;
    };
    let Node::Binary(B::Mul, x, k) = &**main else {
        return None;
    };
    let Node::Binary(B::Mul, y, tail) = &**lo else {
        return None;
    };
    let Node::Unary(U::Neg, shift) = &**minus else {
        return None;
    };
    let Node::Binary(B::Add, bias, offset) = &**shift else {
        return None;
    };
    let Node::Binary(B::Add, scaled, m) = &**q else {
        return None;
    };
    let Node::Binary(B::Mul, sat, span) = &**scaled else {
        return None;
    };
    let Node::Saturate(t) = &**sat else {
        return None;
    };
    let Node::Binary(B::Add, linear, half) = &**t else {
        return None;
    };
    let Node::Binary(B::Mul, z, slope) = &**linear else {
        return None;
    };
    let bits = |v: &X| v.number().map(|f| (f as f32).to_bits());
    if bias != q
        || x != y
        || x != z
        || bits(half) != Some(0x3f000000)
        || bits(offset) != Some(0xcb40007f)
        || bits(span) != Some(0x437c0000)
        || bits(m) != Some(0x4b400001)
    {
        return None;
    }
    let arg = match (bits(k)?, bits(tail)?, bits(slope)?) {
        (0xbfb8aa3b, 0xb2a57060, 0xbbbb989d) => un(U::Neg, x.clone()),
        (0x3fb8aa3b, 0x32a57060, 0x3bbb989d) => x.clone(),
        _ => return None,
    };
    if split_log {
        // Some graphs explicitly retain both halves of the base conversion.
        let scaled = bin(B::Add, main.clone(), lo.clone());
        return Some(un(
            U::Exp,
            bin(B::Mul, scaled, lit(f64::from(std::f32::consts::LN_2))),
        ));
    }
    Some(un(U::Exp, arg))
}
