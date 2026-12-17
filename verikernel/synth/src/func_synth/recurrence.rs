//! Project one iteration of a tiled recurrence. Keep address provenance separate
//! from register equations: coordinates in different tiles are rebased to the
//! same symbolic row, while every fragment and accumulator must be accounted for.
use super::*;
use ptx::abi::{ResolvedParamTarget, resolve_entry_params};
use verikernel_certified::func_dag::{
    ChunkedWyRecurrenceCert, Equation, PagedAttentionRecurrenceCert, SpecializedCert,
};

fn reg(x: &Operand) -> Result<&str, String> {
    match x {
        Operand::Reg(r) => Ok(r),
        _ => Err("expected recurrence register".into()),
    }
}
fn tuple(x: &Operand) -> Result<Vec<&str>, String> {
    let Operand::Tuple(xs) = x else {
        return Err("expected register tuple".into());
    };
    xs.iter().map(reg).collect()
}
fn eq(actual: E) -> Equation {
    Equation {
        actual,
        witness: FuncProof::CanonEq,
    }
}
fn sum(id: u32, n: i64, body: E) -> E {
    E::ReduceSum {
        var_id: id,
        lo: 0,
        hi: n,
        body: Box::new(body),
    }
}
fn load(id: u32, offset: E) -> E {
    unary(U::Load(id), offset)
}
fn flat(row: u32, n: i64, col: u32) -> E {
    binary(B::Add, binary(B::Mul, E::Atom(row), int(n)), E::Atom(col))
}
fn require(ok: bool, what: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("recurrence mismatch: {what}"))
    }
}
fn dim(spec: &OpSpec, name: &str, ty: SpecDType) -> Result<Vec<String>, String> {
    let Some(ParamSpec::Buffer { shape, dtype, .. }) =
        spec.params.iter().find(|p| p.name() == name)
    else {
        return Err("expected tensor parameter".into());
    };
    require(*dtype == ty, "tensor dtype")?;
    Ok(shape.clone())
}

struct Mma<'a> {
    a: Vec<&'a str>,
    b: (&'a str, i64),
    d: Vec<&'a str>,
    trans: bool,
    barriers: usize,
}
struct Trace<'a> {
    loads: BTreeMap<&'a str, (&'a str, i64)>,
    seeds: BTreeMap<&'a str, u32>,
    barriers: usize,
    ops: Vec<&'a PtxInst>,
    defs: BTreeMap<&'a str, &'a PtxInst>,
    stores: Vec<(&'a str, i64, &'a str)>,
    loop_stores: usize,
    carried_max: Option<(&'a str, &'a str)>,
    shared: Vec<(&'a str, i64, &'a str)>,
    copies: Vec<(&'a str, i64, &'a str, &'a str)>,
    tiles: Vec<Mma<'a>>,
    predicates: Vec<&'a PtxInst>,
    loop_step: i64,
}
impl<'a> Trace<'a> {
    fn new(entry: &'a PtxEntry, spec: &'a OpSpec, launch: &LaunchBinding) -> Result<Self, String> {
        let mut params = BTreeMap::new();
        for p in resolve_entry_params(entry, spec, launch).map_err(|e| e.to_string())? {
            if let ResolvedParamTarget::SpecParam { spec_idx } = p.target
                && matches!(spec.params[spec_idx], ParamSpec::Buffer { .. })
            {
                params.insert(p.ptx_name, spec.params[spec_idx].name());
            }
        }
        let mut ptr = BTreeMap::<&str, (&str, i64)>::new();
        for s in &entry.shared {
            ptr.insert(&s.name, (&s.name, 0));
        }
        let addr =
            |p: &Operand, ptr: &BTreeMap<&str, (&'a str, i64)>| -> Result<(&'a str, i64), String> {
                let Operand::Mem { base, offset } = p else {
                    return Err("expected memory operand".into());
                };
                let (name, k) = ptr
                    .get(base.as_str())
                    .ok_or("unresolved recurrence pointer")?;
                Ok((name, k.checked_add(*offset).ok_or("address overflow")?))
            };
        let mut trace = Self {
            loads: BTreeMap::new(),
            seeds: BTreeMap::new(),
            barriers: 0,
            ops: vec![],
            defs: BTreeMap::new(),
            stores: vec![],
            loop_stores: 0,
            carried_max: None,
            shared: vec![],
            copies: vec![],
            tiles: vec![],
            predicates: vec![],
            loop_step: 0,
        };
        let mut matrices = BTreeMap::new();
        let mut bars = 0;
        let mut backedges = 0;
        let mut exit = None;
        let mut loop_done = false;
        let mut current_label = None;
        let mut header = None;
        let mut committed = false;
        let mut waited = false;
        for stmt in &entry.stmts {
            if let PtxStmt::Label { name, .. } = stmt {
                current_label = Some(name);
                if Some(name) == exit {
                    require(backedges == 1, "loop exit before backedge")?;
                    loop_done = true;
                }
            }
            let PtxStmt::Inst(i) = stmt else { continue };
            require(
                i.guard.is_none() || i.opcode == "bra",
                "predicated arithmetic",
            )?;
            let mnemonic = i.full_mnemonic();
            let op = mnemonic.as_str();
            let args = i.operands.as_slice();
            if let Some(Operand::Reg(d)) = args.first() {
                trace.defs.insert(d, i);
            }
            match (op, args) {
                ("ld.param.u64", [d, Operand::Mem { base, offset: 0 }]) => {
                    ptr.insert(
                        reg(d)?,
                        (*params.get(base).ok_or("unbound recurrence buffer")?, 0),
                    );
                }
                ("mov.u32", [d, Operand::Ident(s)]) => {
                    let p = *ptr.get(s.as_str()).ok_or("missing shared tile")?;
                    ptr.insert(reg(d)?, p);
                }
                ("mad.lo.u32" | "mad.wide.u32" | "add.u32" | "add.u64", [d, rest @ ..]) => {
                    if let Some(&(name, k)) = rest
                        .iter()
                        .filter_map(|x| reg(x).ok().and_then(|r| ptr.get(r)))
                        .next()
                    {
                        let extra = match rest {
                            [_, Operand::ImmInt(x)] => *x,
                            _ => 0,
                        };
                        ptr.insert(
                            reg(d)?,
                            (name, k.checked_add(extra).ok_or("tile offset overflow")?),
                        );
                    }
                    if let [src, Operand::ImmInt(delta)] = rest
                        && d == src
                        && op == "add.u32"
                    {
                        let test = trace.predicates.first().ok_or("missing loop predicate")?;
                        require(
                            test.operands.get(1) == Some(d) && trace.loop_step == 0,
                            "loop induction variable",
                        )?;
                        trace.loop_step = *delta;
                    }
                }
                ("ld.global.u32" | "ld.global.f32", [d, p]) => {
                    require(
                        trace.loads.insert(reg(d)?, addr(p, &ptr)?).is_none(),
                        "load register reuse",
                    )?;
                }
                ("st.global.u32" | "st.global.f32" | "st.shared.u32", [p, x]) => {
                    let (s, k) = addr(p, &ptr)?;
                    let row = (s, k, reg(x)?);
                    if i.has_modifier("shared") {
                        require(exit.is_some() && !loop_done, "shared staging outside loop")?;
                        trace.shared.push(row)
                    } else {
                        require(exit.is_some(), "output before loop")?;
                        if !loop_done {
                            trace.loop_stores += 1;
                        }
                        trace.stores.push(row)
                    }
                }
                ("cp.async.cg.shared.global", [to, from, Operand::ImmInt(16), size]) => {
                    require(!committed && exit.is_some() && !loop_done, "late tile copy")?;
                    let (s, k) = addr(to, &ptr)?;
                    let (input, _) = addr(from, &ptr)?;
                    require(
                        matches!(
                            trace.defs.get(reg(size)?).map(|v| v.operands.as_slice()),
                            Some([_, Operand::ImmInt(16)])
                        ),
                        "short tile copy",
                    )?;
                    let Operand::Mem { base, .. } = from else {
                        return Err("copy source".into());
                    };
                    trace.copies.push((s, k, input, base));
                }
                ("cp.async.commit_group", []) => {
                    require(!committed && !trace.copies.is_empty(), "invalid copy group")?;
                    committed = true;
                }
                ("cp.async.wait_group", [Operand::ImmInt(0)]) if committed => waited = true,
                ("bar.sync", [Operand::ImmInt(0)]) => {
                    require(!committed || waited, "copy not completed")?;
                    bars += 1;
                }
                (
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16"
                    | "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16",
                    [d, p],
                ) => {
                    let pair = tuple(d)?;
                    require(pair.len() == 2, "B register width")?;
                    matrices.insert(pair, (addr(p, &ptr)?, i.has_modifier("trans")));
                }
                ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", [d, a, b, c]) => {
                    let (b, trans) = matrices
                        .remove(&tuple(b)?)
                        .ok_or("missing matrix producer")?;
                    let (a, d) = (tuple(a)?, tuple(d)?);
                    require(
                        a.len() == 4 && d.len() == 4 && tuple(c)? == d,
                        "MMA accumulation chain",
                    )?;
                    trace.tiles.push(Mma {
                        a,
                        b,
                        d,
                        trans,
                        barriers: bars,
                    });
                }
                ("setp.lt.u32" | "setp.eq.u32", [_, iv, _]) => {
                    if trace.predicates.is_empty() {
                        let start = trace.definition(reg(iv)?)?;
                        require(
                            current_label.is_some()
                                && op == "setp.lt.u32"
                                && start.full_mnemonic() == "mov.u32"
                                && start.operands.get(1) == Some(&Operand::ImmInt(0)),
                            "loop initial rank",
                        )?;
                        header = current_label;
                    }
                    trace.predicates.push(i);
                }
                ("bra", [Operand::Ident(label)]) => {
                    if let Some(g) = &i.guard {
                        require(
                            g.negated
                                && trace
                                    .predicates
                                    .last()
                                    .and_then(|t| t.operands.first())
                                    .and_then(|x| reg(x).ok())
                                    == Some(&g.pred_reg),
                            "loop guard",
                        )?;
                        if !loop_done {
                            require(
                                exit.is_none() && trace.predicates.len() == 1,
                                "unexpected loop guard",
                            )?;
                            exit = Some(label);
                        }
                    } else {
                        require(
                            Some(label) == header && exit.is_some() && trace.loop_step > 0,
                            "wrong backedge",
                        )?;
                        backedges += 1;
                        trace.barriers = bars;
                        require(!trace.tiles.is_empty(), "backedge before tile update")?;
                    }
                }
                ("mov.f32", [d, Operand::ImmF32Bits(bits)]) => {
                    require(
                        trace.seeds.insert(reg(d)?, *bits).is_none(),
                        "accumulator reset",
                    )?;
                }
                ("mov.f32", [d, x]) => {
                    require(
                        !loop_done && trace.carried_max.replace((reg(d)?, reg(x)?)).is_none(),
                        "unexpected accumulator overwrite",
                    )?;
                }
                (
                    "ld.param.u32" | "mov.u32" | "mul.wide.u32" | "mul.lo.u32" | "shr.u32"
                    | "and.b32" | "min.u32" | "sub.s32" | "ret",
                    _,
                ) => (),
                (
                    "mov.b32" | "cvt.f32.bf16" | "cvt.rn.bf16x2.f32" | "add.f32" | "sub.f32"
                    | "fma.rn.f32" | "mul.f32" | "div.rn.f32" | "max.f32" | "selp.f32"
                    | "shfl.sync.bfly.b32" | "ex2.approx.f32" | "ex2.approx.ftz.f32"
                    | "lg2.approx.f32",
                    _,
                ) => trace.ops.push(i),
                _ => return Err(format!("unsupported recurrence instruction {op}")),
            }
        }
        require(
            loop_done
                && backedges == 1
                && matrices.is_empty()
                && bars == trace.barriers
                && (trace.copies.is_empty() || waited),
            "recurrence control flow",
        )?;
        for p in &spec.params {
            if matches!(
                p,
                ParamSpec::Buffer {
                    access: BufferAccess::Out | BufferAccess::InOut,
                    ..
                }
            ) {
                require(
                    trace.stores.iter().any(|s| s.0 == p.name()),
                    "missing output",
                )?;
            }
        }
        Ok(trace)
    }
    fn source(&self, r: &str) -> Result<(&'a str, i64), String> {
        self.loads
            .get(r)
            .copied()
            .ok_or_else(|| format!("missing source of {r}"))
    }
    fn definition(&self, r: &str) -> Result<&'a PtxInst, String> {
        self.defs
            .get(r)
            .copied()
            .ok_or_else(|| format!("missing producer of {r}"))
    }
    fn next(&mut self, op: &str) -> Result<&'a [Operand], String> {
        let i = self.ops.pop().ok_or("incomplete scalar recurrence")?;
        if i.full_mnemonic() != op {
            return Err(format!(
                "ptx:{} expected {op}, found {}",
                i.line,
                i.full_mnemonic()
            ));
        }
        Ok(&i.operands)
    }
    fn calc(&mut self, op: &str, inputs: &[&str]) -> Result<&'a str, String> {
        let (d, args) = self
            .next(op)?
            .split_first()
            .ok_or("missing recurrence destination")?;
        require(
            args.len() == inputs.len()
                && args
                    .iter()
                    .zip(inputs)
                    .all(|(x, r)| reg(x).ok() == Some(*r)),
            op,
        )?;
        reg(d)
    }
    fn scale(&mut self, x: &str, k: f32) -> Result<&'a str, String> {
        let [d, src, Operand::ImmF32Bits(bits)] = self.next("mul.f32")? else {
            return Err("missing scale".into());
        };
        require(
            reg(src)? == x && *bits == k.to_bits(),
            "scale or exponent base",
        )?;
        reg(d)
    }
}

impl<'a> Trace<'a> {
    fn quad(&mut self, op: &str, x: [&'a str; 4]) -> Result<&'a str, String> {
        let a = self.calc(op, &x[..2])?;
        let b = self.calc(op, &x[2..])?;
        let mut y = self.calc(op, &[a, b])?;
        for stride in [2, 1] {
            let [
                d,
                src,
                Operand::ImmInt(step),
                Operand::ImmInt(31),
                Operand::ImmInt(4294967295),
            ] = self.next("shfl.sync.bfly.b32")?
            else {
                return Err("invalid quad reduction".into());
            };
            require(*step == stride && reg(src)? == y, "quad shuffle")?;
            y = self.calc(op, &[y, reg(d)?])?;
        }
        Ok(y)
    }
    fn zero(&self, r: &str) -> bool {
        self.definition(r).is_ok_and(|i| {
            i.opcode == "mov" && matches!(i.operands.get(1), Some(Operand::ImmF32Bits(0)))
        })
    }
    fn attention(&mut self, spec: &OpSpec, op: &MathOp) -> Result<SpecializedCert, String> {
        let MathOp::Attention {
            q,
            k,
            v,
            scale,
            kv_lens: Some(lens),
            page_table: Some(table),
            out,
            out_lse,
            causal: false,
            swa_window: None,
            varlen_cu_seqlens: None,
            score_softcap: None,
            score_bias: None,
            sinks: None,
        } = op
        else {
            return Err("unsupported attention mask".into());
        };
        let qs = dim(spec, q, SpecDType::Bf16)?;
        let ks = dim(spec, k, SpecDType::Bf16)?;
        let pages = dim(spec, table, SpecDType::U32)?;
        require(
            qs.get(1..).is_some_and(|d| d == ["16", "1", "256"])
                && ks.get(1..).is_some_and(|d| d == ["4", "2", "256"])
                && dim(spec, v, SpecDType::Bf16)? == ks
                && dim(spec, out, SpecDType::F32)? == qs
                && pages.len() == 2
                && pages[0] == qs[0]
                && dim(spec, lens, SpecDType::U32)? == qs[..1],
            "paged attention geometry",
        )?;
        require(
            self.tiles.len() == 40
                && self.barriers == 2
                && self.copies.len() == 8
                && self.loop_step == 16
                && self.loop_stores == 0
                && self.predicates.len() == 5 + usize::from(out_lse.is_some())
                && self.stores.len() == 16 + usize::from(out_lse.is_some()),
            "attention tile coverage",
        )?;
        let [_, iv, n] = self.predicates[0].operands.as_slice() else {
            return Err("missing attention loop".into());
        };
        require(self.source(reg(n)?)?.0 == lens, "KV length")?;
        let shared = self.copies[0].0;
        for (j, &(s, off, buffer, from)) in self.copies.iter().enumerate() {
            require(
                s == shared
                    && off == (j / 2 * 2112 + j % 2 * 8448) as i64
                    && buffer == if j % 2 == 0 { k } else { v },
                "K/V staging",
            )?;
            let [_, _, delta] = self.definition(from)?.operands.as_slice() else {
                return Err("KV pointer".into());
            };
            let [_, row, Operand::ImmInt(1024)] = self.definition(reg(delta)?)?.operands.as_slice()
            else {
                return Err("KV row stride".into());
            };
            let [_, page, Operand::ImmInt(4), col] =
                self.definition(reg(row)?)?.operands.as_slice()
            else {
                return Err("page stride".into());
            };
            let page = self.definition(reg(page)?)?;
            let col = self.definition(reg(col)?)?;
            require(
                page.opcode == "min"
                    && col.opcode == "and"
                    && col.operands.get(2) == Some(&Operand::ImmInt(3)),
                "page bound or column",
            )?;
            let selected = reg(page.operands.get(1).ok_or("page load")?)?;
            require(self.source(selected)?.0 == table, "page table")?;
            let Operand::Mem { base, .. } = self
                .definition(selected)?
                .operands
                .get(1)
                .ok_or("page address")?
            else {
                return Err("page address".into());
            };
            let [_, ptr, index] = self.definition(base)?.operands.as_slice() else {
                return Err("page address".into());
            };
            let [_, _, pitch] = self.definition(reg(ptr)?)?.operands.as_slice() else {
                return Err("page pitch".into());
            };
            let width = dimension(spec, &pages[1])?.fixed()?;
            require(
                self.definition(reg(pitch)?)?.operands.get(2)
                    == Some(&Operand::ImmInt(
                        width.checked_mul(4).ok_or("pitch overflow")?,
                    )),
                "page row pitch",
            )?;
            let [_, group, Operand::ImmInt(4)] = self.definition(reg(index)?)?.operands.as_slice()
            else {
                return Err("page element width".into());
            };
            let shift = self.definition(reg(group)?)?;
            let clamp = self.definition(reg(col.operands.get(1).ok_or("slot rank")?)?)?;
            let [_, rank, bound] = clamp.operands.as_slice() else {
                return Err("invalid rank clamp".into());
            };
            let rank = self.definition(reg(rank)?)?;
            let last = self.definition(reg(bound)?)?;
            require(
                clamp.full_mnemonic() == "min.u32"
                    && last.full_mnemonic() == "sub.s32"
                    && last.operands.get(1) == Some(n)
                    && last.operands.get(2) == Some(&Operand::ImmInt(1))
                    && rank.full_mnemonic() == "add.u32"
                    && rank.operands.get(2) == Some(&Operand::ImmInt((j / 2 * 4) as i64)),
                "staged rank clamp",
            )?;
            let origin = self.definition(reg(rank.operands.get(1).ok_or("rank origin")?)?)?;
            require(
                origin.full_mnemonic() == "add.u32" && origin.operands.get(1) == Some(iv),
                "rank loop offset",
            )?;
            require(
                shift.opcode == "shr"
                    && shift.operands.get(2) == Some(&Operand::ImmInt(2))
                    && shift.operands.get(1) == col.operands.get(1),
                "page/slot split",
            )?;
        }
        let mut scores = [""; 4];
        for (j, t) in self.tiles[..32].iter().enumerate() {
            let offset = (j / 2 * 32) as i64;
            require(
                t.barriers == 1
                    && !t.trans
                    && t.b == (shared, offset + (j % 2 * 4224) as i64)
                    && t.d == self.tiles[j % 2].d,
                "QK fragment",
            )?;
            for (r, &a) in t.a.iter().enumerate() {
                require(
                    self.source(a)? == (q, offset + (r / 2 * 16) as i64),
                    "query slice",
                )?;
            }
            if j < 2 {
                require(t.d.iter().all(|r| self.zero(r)), "score seed")?;
                scores[j * 2..j * 2 + 2].copy_from_slice(&t.d[..2]);
            }
        }
        let mut acc = BTreeSet::new();
        for t in self.tiles[..2].iter().chain(&self.tiles[32..]) {
            require(
                t.d.iter().all(|r| acc.insert(*r)),
                "aliased score or numerator accumulator",
            )?;
        }
        let mut sentinel = None;
        for (j, x) in scores.iter_mut().enumerate() {
            require(f64::from(*scale as f32) == *scale, "score scale precision")?;
            let scaled = self.scale(x, (*scale as f32) * std::f32::consts::LOG2_E)?;
            let [pred, rank, limit] = self.predicates[j + 1].operands.as_slice() else {
                return Err("score predicate".into());
            };
            let rank = self.definition(reg(rank)?)?;
            let [_, base, Operand::ImmInt(off)] = rank.operands.as_slice() else {
                return Err("score rank".into());
            };
            require(
                rank.opcode == "add"
                    && self.definition(reg(base)?)?.operands.get(1) == Some(iv)
                    && *off == [0, 1, 8, 9][j]
                    && limit == n
                    && self.predicates[j + 1].full_mnemonic() == "setp.lt.u32",
                "rank mask",
            )?;
            let [d, a, b, p] = self.next("selp.f32")? else {
                return Err("score select".into());
            };
            let bits = self.definition(reg(b)?)?.operands.get(1);
            require(
                reg(a)? == scaled
                    && p == pred
                    && matches!(bits,Some(Operand::ImmF32Bits(k)) if f32::from_bits(*k)< -1e20)
                    && sentinel.is_none_or(|s| Some(s) == bits),
                "masked score",
            )?;
            sentinel = bits;
            *x = reg(d)?;
        }
        let max = self.quad("max.f32", scores)?;
        let [next, old, block] = self.next("max.f32")? else {
            return Err("online maximum".into());
        };
        require(
            reg(block)? == max
                && self
                    .seeds
                    .get(reg(old)?)
                    .is_some_and(|k| sentinel == Some(&Operand::ImmF32Bits(*k))),
            "tile maximum",
        )?;
        let mut weights = [""; 4];
        let mut alpha = "";
        for (j, x) in std::iter::once(reg(old)?).chain(scores).enumerate() {
            let diff = self.calc("sub.f32", &[x, reg(next)?])?;
            let weight = self.calc("ex2.approx.ftz.f32", &[diff])?;
            if j == 0 {
                alpha = weight;
            } else {
                weights[j - 1] = weight;
            }
        }
        let total = self.quad("add.f32", weights)?;
        let [l, prev, a, t] = self.next("fma.rn.f32")? else {
            return Err("online denominator".into());
        };
        require(
            l == prev
                && self.seeds.get(reg(l)?) == Some(&0)
                && reg(a)? == alpha
                && reg(t)? == total,
            "denominator update",
        )?;
        let lo = self.calc("cvt.rn.bf16x2.f32", &[weights[1], weights[0]])?;
        let hi = self.calc("cvt.rn.bf16x2.f32", &[weights[3], weights[2]])?;
        let mut columns = vec![];
        for j in 0..8 {
            let tile = &self.tiles[32 + j];
            require(
                tile.trans
                    && tile.barriers == 1
                    && tile.b == (shared, 8448 + (j * 16) as i64)
                    && tile.a == [lo, lo, hi, hi],
                "PV fragment",
            )?;
            let pair = [tile.d[0], tile.d[1]];
            for acc in pair {
                require(
                    self.seeds.get(acc) == Some(&0) && self.calc("mul.f32", &[acc, alpha])? == acc,
                    "numerator rescale",
                )?;
                columns.push(acc);
            }
        }
        require(
            columns.iter().collect::<BTreeSet<_>>().len() == 16,
            "aliased numerator columns",
        )?;
        require(
            self.carried_max == Some((reg(old)?, reg(next)?)),
            "loop-carried maximum",
        )?;
        for (j, num) in columns.iter().enumerate() {
            let result = self.calc("div.rn.f32", &[num, reg(l)?])?;
            require(
                self.stores[j] == (out, (j / 2 * 32 + j % 2 * 4) as i64, result),
                "normalized output store",
            )?;
        }
        if let Some(name) = out_lse {
            let writer = self.predicates[5];
            require(
                writer.full_mnemonic() == "setp.eq.u32"
                    && writer.operands.get(2) == Some(&Operand::ImmInt(0)),
                "log-sum-exp writer",
            )?;
            let log = self.calc("lg2.approx.f32", &[reg(l)?])?;
            let combined = self.calc("add.f32", &[reg(old)?, log])?;
            let result = self.scale(combined, std::f32::consts::LN_2)?;
            require(
                self.stores[16] == (name, 0, result) && dim(spec, name, SpecDType::F32)? == qs[..3],
                "split log-sum-exp store",
            )?;
        }
        require(self.ops.is_empty(), "unaccounted attention operations")?;
        // Work in natural-score coordinates. The loop covers sixteen valid
        // rank slots per full tile; a masked tail contributes no weight.
        let n = self.loop_step;
        let page = load(0, flat(3, n, 4));
        let score = load(1, dup_expr(&page));
        let maximum = E::ReduceMax {
            var_id: 4,
            lo: 0,
            hi: n,
            body: Box::new(dup_expr(&score)),
        };
        let m = binary(B::Max, E::Atom(0), maximum);
        let weight = |x| unary(U::Exp, binary(B::Sub, x, dup_expr(&m)));
        let alpha = weight(E::Atom(0));
        let w = weight(score);
        let update = |prev, term| {
            binary(
                B::Add,
                sum(4, n, term),
                binary(B::Mul, E::Atom(prev), dup_expr(&alpha)),
            )
        };
        let l = update(1, dup_expr(&w));
        let o = update(2, binary(B::Mul, w, load(2, page)));
        let output = eq(binary(B::Div, dup_expr(&o), dup_expr(&l)));
        let log_sum_exp = out_lse
            .as_ref()
            .map(|_| eq(binary(B::Add, dup_expr(&m), unary(U::Log, dup_expr(&l)))));
        Ok(SpecializedCert::PagedAttention(
            PagedAttentionRecurrenceCert {
                ranks: n as u32,
                m_next: eq(m),
                alpha: eq(alpha),
                l_next: eq(l),
                o_next: eq(o),
                output,
                log_sum_exp: log_sum_exp.map(Box::new),
            },
        ))
    }
}

impl<'a> Trace<'a> {
    fn unpack(&mut self, packed: &str) -> Result<[&'a str; 2], String> {
        let [parts, x] = self.next("mov.b32")? else {
            return Err("missing packed pair".into());
        };
        let parts = tuple(parts)?;
        require(reg(x)? == packed && parts.len() == 2, "packed pair order")?;
        Ok([
            self.calc("cvt.f32.bf16", &parts[..1])?,
            self.calc("cvt.f32.bf16", &parts[1..])?,
        ])
    }
    fn wy(&mut self, spec: &OpSpec, op: &MathOp) -> Result<SpecializedCert, String> {
        let MathOp::ChunkedWy {
            u,
            w,
            q,
            a,
            k_tail_t,
            p,
            decay,
            state_inout: state,
            out,
            seq_counts,
            seq_starts,
        } = op
        else {
            return Err("expected chunk recurrence".into());
        };
        let us = dim(spec, u, SpecDType::Bf16)?;
        let ss = dim(spec, state, SpecDType::F32)?;
        require(
            us.get(1..).is_some_and(|d| d == ["32", "64", "128"])
                && ss.get(1..).is_some_and(|d| d == ["32", "128", "128"])
                && dim(spec, out, SpecDType::Bf16)? == us
                && dim(spec, w, SpecDType::Bf16)? == us
                && dim(spec, p, SpecDType::F32)? == us[..3]
                && dim(spec, decay, SpecDType::F32)? == us[..2],
            "chunk geometry",
        )?;
        let mut query = us.clone();
        query[1] = "16".to_owned();
        let mut gram = us.clone();
        gram[3] = us[2].clone();
        let mut tail = us.clone();
        tail.swap(2, 3);
        require(
            dim(spec, q, SpecDType::Bf16)? == query
                && dim(spec, a, SpecDType::Bf16)? == gram
                && dim(spec, k_tail_t, SpecDType::Bf16)? == tail
                && dim(spec, seq_counts, SpecDType::U32)? == ss[..1]
                && dim(spec, seq_starts, SpecDType::U32)? == ss[..1],
            "chunk matrix shapes",
        )?;
        require(
            self.predicates.len() == 1
                && self.barriers == 3
                && self.loop_step == 1
                && self.loop_stores == 4
                && self.carried_max.is_none()
                && self.tiles.len() == 56
                && self.shared.len() == 12
                && self.stores.len() == 20,
            "chunk coverage",
        )?;
        let [_, iv, count] = self.predicates[0].operands.as_slice() else {
            return Err("missing chunk range".into());
        };
        let start_plus_iv = self.defs.values().any(|i| {
            let [_, start, j] = i.operands.as_slice() else {
                return false;
            };
            i.full_mnemonic() == "add.u32"
                && j == iv
                && reg(start).is_ok_and(|r| self.source(r).is_ok_and(|v| v.0 == seq_starts))
        });
        require(
            self.source(reg(count)?)?.0 == seq_counts && start_plus_iv,
            "sequence range",
        )?;
        let s_tile = self.shared[0].0;
        let v_tile = self.shared[8].0;
        require(s_tile != v_tile, "state and new values alias")?;
        let pair_offset = |j: usize, pitch: i64| {
            (j % 2) as i64 * pitch + ((j / 2) % 2) as i64 * 16 + (j / 4) as i64 * pitch * 8
        };
        let mut old = vec![];
        for j in 0..8 {
            let [packed, hi, lo] = self.next("cvt.rn.bf16x2.f32")? else {
                return Err("missing state pack".into());
            };
            require(
                self.shared[j] == (s_tile, pair_offset(j, 384), reg(packed)?),
                "state staging offset",
            )?;
            for (z, r) in [lo, hi].into_iter().enumerate() {
                let r = reg(r)?;
                let off = pair_offset(j, 4096) + (j % 4 / 2) as i64 * 16 + z as i64 * 4;
                require(
                    self.source(r)? == (state, off)
                        && self.stores[4 + old.len()] == (state, off, r),
                    "persistent state binding",
                )?;
                old.push(r);
            }
        }
        let mut results = vec![];
        for (start, steps, source, offset) in [
            (0, 8, w, 0),
            (16, 8, q, 0),
            (32, 4, a, 0),
            (40, 4, k_tail_t, 0),
            (48, 4, k_tail_t, 8192),
        ] {
            let mut acc = vec![];
            for j in 0..2 * steps {
                let t = &self.tiles[start + j];
                let stage = if start < 32 { 1 } else { 2 };
                require(
                    t.trans
                        && t.barriers == stage
                        && t.b
                            == (
                                if stage == 1 { s_tile } else { v_tile },
                                (j / 2 * 768 + j % 2 * 16) as i64,
                            ),
                    "state fragment binding",
                )?;
                for (lane, r) in t.a.iter().enumerate() {
                    let byte =
                        offset + (j / 2 * 32 + lane % 2 * steps * 256 + lane / 2 * 16) as i64;
                    require(self.source(r)? == (source, byte), "chunk operand slice")?;
                }
                if j < 2 {
                    require(t.d.iter().all(|r| self.zero(r)), "nonzero dot seed")?;
                    acc.extend_from_slice(&t.d);
                } else {
                    require(t.d == self.tiles[start + j % 2].d, "broken accumulation")?;
                }
            }
            require(
                acc.iter().collect::<BTreeSet<_>>().len() == 8,
                "aliased accumulators",
            )?;
            results.push(acc);
        }
        let mut prior = vec![];
        for j in 0..4 {
            let packed = self
                .loads
                .iter()
                .find(|(_, v)| **v == (u.as_str(), pair_offset(j, 2048)))
                .map(|(&r, _)| r)
                .ok_or("missing U fragment")?;
            let pair = self.unpack(packed)?;
            let lo = self.calc("sub.f32", &[pair[0], results[0][2 * j]])?;
            let hi = self.calc("sub.f32", &[pair[1], results[0][2 * j + 1]])?;
            let packed = self.calc("cvt.rn.bf16x2.f32", &[hi, lo])?;
            require(
                self.shared[8 + j] == (v_tile, pair_offset(j, 384), packed),
                "new-value staging",
            )?;
            let gain = self
                .loads
                .iter()
                .find(|(_, v)| **v == (p.as_str(), (j % 2 * 32) as i64))
                .map(|(&r, _)| r)
                .ok_or("missing prefix")?;
            let [scaled, src, Operand::ImmF32Bits(k)] = self.next("mul.f32")? else {
                return Err("invalid prefix scale".into());
            };
            require(
                self.source(reg(src)?)? == self.source(gain)?
                    && *k == std::f32::consts::LOG2_E.to_bits(),
                "prefix exponent",
            )?;
            let gain = self.calc("ex2.approx.f32", &[reg(scaled)?])?;
            let lo = self.calc("mul.f32", &[gain, results[1][2 * j]])?;
            let hi = self.calc("mul.f32", &[gain, results[1][2 * j + 1]])?;
            let packed = self.calc("cvt.rn.bf16x2.f32", &[hi, lo])?;
            prior.extend(self.unpack(packed)?);
        }
        for j in 0..4 {
            let lo = self.calc("add.f32", &[prior[2 * j], results[2][2 * j]])?;
            let hi = self.calc("add.f32", &[prior[2 * j + 1], results[2][2 * j + 1]])?;
            let packed = self.calc("cvt.rn.bf16x2.f32", &[hi, lo])?;
            require(
                self.stores[j] == (out, pair_offset(j, 2048), packed),
                "chunk output binding",
            )?;
        }
        for (i, r) in old.iter().enumerate() {
            let [d, c, s, x] = self.next("fma.rn.f32")? else {
                return Err("missing state update".into());
            };
            require(
                reg(d)? == *r
                    && s == d
                    && self.source(reg(c)?)?.0 == decay
                    && reg(x)? == results[3 + i / 8][i % 8],
                "state update binding",
            )?;
        }
        require(self.ops.is_empty(), "extra chunk arithmetic")?;
        let d = dimension(spec, &us[3])?.fixed()?;
        let n = dimension(spec, &us[2])?.fixed()?;
        let round = |x| unary(U::Cast(16), x);
        let dot = |matrix, row| {
            sum(
                1,
                d,
                binary(
                    B::Mul,
                    load(matrix, flat(row, d, 1)),
                    round(load(2, E::Atom(1))),
                ),
            )
        };
        let new = |row| round(binary(B::Sub, load(0, E::Atom(row)), dot(1, row)));
        let product =
            |matrix, row| sum(2, n, binary(B::Mul, load(matrix, flat(row, n, 2)), new(2)));
        let prior = round(binary(
            B::Mul,
            unary(U::Exp, load(4, E::Atom(0))),
            dot(3, 0),
        ));
        let output = round(binary(B::Add, dup_expr(&prior), product(5, 0)));
        let state = binary(
            B::Add,
            product(6, 3),
            binary(B::Mul, E::Atom(4), load(2, E::Atom(3))),
        );
        Ok(SpecializedCert::ChunkedWy(ChunkedWyRecurrenceCert {
            state_width: d as u32,
            chunk_width: n as u32,
            v_new: eq(new(0)),
            prior: eq(prior),
            output: eq(output),
            s_next: eq(state),
        }))
    }
}
pub(super) fn project(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<Option<SynthesizedFunctional>, String> {
    let [op @ (MathOp::Attention { .. } | MathOp::ChunkedWy { .. })] = spec.math.as_slice() else {
        return Ok(None);
    };
    require(launch.block == [128, 1, 1], "tiled recurrence block")?;
    match op {
        MathOp::Attention { q, .. } => {
            let qs = dim(spec, q, SpecDType::Bf16)?;
            require(
                launch.grid[0] == "2"
                    && qs.first() == Some(&launch.grid[1])
                    && launch.grid[2] == "1",
                "query grid",
            )?;
        }
        MathOp::ChunkedWy { state_inout, .. } => {
            let ss = dim(spec, state_inout, SpecDType::F32)?;
            require(
                ss.first() == Some(&launch.grid[0])
                    && launch.grid[1] == "32"
                    && launch.grid[2] == "8",
                "state grid",
            )?;
        }
        _ => return Err("missing recurrence".into()),
    }
    let mut t = Trace::new(entry, spec, launch)?;
    t.ops.reverse();
    let mut binary32_literals = vec![];
    let mut pv_weight_pack_sites = vec![];
    let cert = match op {
        MathOp::Attention { out_lse, .. } => {
            pv_weight_pack_sites.extend(
                t.ops
                    .iter()
                    .filter(|i| i.has_modifier("bf16x2"))
                    .map(|i| i.site_id),
            );
            if out_lse.is_some() {
                let site = t.ops.first().ok_or("missing log conversion")?.site_id;
                binary32_literals.push(binary32_literal(site, std::f64::consts::LN_2)?);
            }
            t.attention(spec, op)?
        }
        _ => t.wy(spec, op)?,
    };
    Ok(Some(SynthesizedFunctional {
        cert: BatchFuncCert {
            stores: vec![],
            specialized: vec![cert],
        },
        binary32_literals,
        pv_weight_pack_sites,
        output_stores_matched: t.stores.len(),
    }))
}
