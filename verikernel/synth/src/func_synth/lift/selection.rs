//! Lift compare/exchanges as complete, barrier-delimited layers. Require both
//! score and index data paths, including all four stores and the tie predicate.
use super::*;
use verikernel_certified::func_dag::{BitonicLayer, SelectionPlan};

struct Stream<'a> {
    code: &'a [PtxStmt],
    pc: usize,
}
impl<'a> Stream<'a> {
    fn peek(&self) -> Result<&'a PtxInst, String> {
        match self.code.get(self.pc) {
            Some(PtxStmt::Inst(i)) if i.guard.is_none() => Ok(i),
            _ => Err("interrupted selection layer".into()),
        }
    }
    fn take(&mut self, op: &str) -> Result<&'a PtxInst, String> {
        let i = self.peek()?;
        if i.full_mnemonic() != op {
            return Err(format!(
                "ptx:{} expected {op}, found {}",
                i.line,
                i.full_mnemonic()
            ));
        }
        self.pc += 1;
        Ok(i)
    }
    fn calc(&mut self, op: &str, args: &[&Operand]) -> Result<&'a Operand, String> {
        let i = self.take(op)?;
        let Some((d, src)) = i.operands.split_first() else {
            return Err("missing selection destination".into());
        };
        if !matches!(d, Operand::Reg(_)) || src.iter().ne(args.iter().copied()) {
            return Err(format!("ptx:{} disconnected {op}", i.line));
        }
        Ok(d)
    }
    fn load(&mut self, op: &str) -> Result<(&'a Operand, &'a Operand), String> {
        let i = self.take(op)?;
        let [d @ Operand::Reg(_), p @ Operand::Mem { .. }] = i.operands.as_slice() else {
            return Err("expected selection load".into());
        };
        Ok((d, p))
    }
    fn store(&mut self, op: &str, addr: &Operand, x: &Operand) -> Result<(), String> {
        let i = self.take(op)?;
        if i.operands.iter().ne([addr, x]) {
            return Err(format!("ptx:{} disconnected selection store", i.line));
        }
        Ok(())
    }
}
fn imm(x: &Operand) -> Result<u32, String> {
    if let Operand::ImmInt(v) = x {
        return u32::try_from(*v).map_err(|_| "invalid selection immediate".into());
    }
    Err("nonconstant selection parameter".into())
}
impl State<'_> {
    fn comparator(
        &mut self,
        code: &mut Stream<'_>,
        block: u32,
        chunk: u32,
    ) -> Result<(String, String, BitonicLayer), String> {
        let tid = self.reg("%tid.x")?.offset()?;
        let shift = code.peek()?;
        let [_, src, bits] = shift.operands.as_slice() else {
            return Err("missing comparator stride".into());
        };
        let stride = 1u32
            .checked_shl(imm(bits)?)
            .filter(|&s| s <= 4096)
            .ok_or("invalid comparator stride")?;
        if self.read(src)?.offset()? != tid {
            return Err("pair not indexed by thread".into());
        }
        // Evaluate the actual PTX address arithmetic. Some generators use a
        // shift/add and others insert a zero bit between high and low parts.
        for _ in 0..8 {
            let i = code.peek()?;
            if i.opcode == "ld" {
                break;
            }
            if !matches!(
                i.full_mnemonic().as_str(),
                "shr.u32" | "and.b32" | "mad.lo.u32" | "add.u32"
            ) {
                return Err("unknown comparator address".into());
            }
            self.step(i)?;
            code.pc += 1;
        }
        let (a, pa) = code.load("ld.shared.f32")?;
        let (ia, pia) = code.load("ld.shared.u32")?;
        let (b, pb) = code.load("ld.shared.f32")?;
        let (ib, pib) = code.load("ld.shared.u32")?;
        let pair = tid.plus(i64::from(chunk * block))?;
        let low = pair
            .add(&pair.split(i64::from(stride))?.0.scale(i64::from(stride))?)?
            .scale(4)?;
        let high = low.plus(i64::from(stride) * 4)?;
        let region = |p: &Operand, q: &Operand| -> Result<String, String> {
            let (Space::Shared(s), x) = self.address(p)? else {
                return Err("not a shared comparator".into());
            };
            if x != low || self.address(q)? != (Space::Shared(s.clone()), high.clone()) {
                return Err(format!("ptx:{} comparator address mismatch", shift.line));
            }
            Ok(s)
        };
        let values = region(pa, pb)?;
        let indices = region(pia, pib)?;
        let gt = code.calc("setp.gt.f32", &[a, b])?;
        let eq = code.calc("setp.eq.f32", &[a, b])?;
        let lt = code.calc("setp.lt.u32", &[ia, ib])?;
        let tie = code.calc("and.pred", &[eq, lt])?;
        let better = code.calc("or.pred", &[gt, tie])?;
        let mask_op = code.take("and.b32")?;
        let [masked, lane, m] = mask_op.operands.as_slice() else {
            return Err("missing direction mask".into());
        };
        let mask = imm(m)?;
        let width = mask
            .checked_add(1)
            .filter(|&n| n <= 8192 && n.is_power_of_two())
            .ok_or("invalid stage mask")?;
        if self.read(lane)?.offset()? != tid {
            return Err("direction is not lane-dependent".into());
        }
        let dir = code.peek()?.full_mnemonic();
        let direction = code.calc(&dir, &[masked, &Operand::ImmInt(i64::from(width / 2))])?;
        for lane in 0..block {
            let observed = match dir.as_str() {
                "setp.lt.u32" => lane & mask < width / 2,
                "setp.eq.u32" => lane & mask == width / 2,
                _ => return Err("unknown direction comparison".into()),
            };
            if observed != ((chunk * block + lane) & mask < width / 2) {
                return Err("wrong comparator direction".into());
            }
        }
        let swap = code.calc("xor.pred", &[better, direction])?;
        let x = code.calc("selp.f32", &[b, a, swap])?;
        let ix = code.calc("selp.u32", &[ib, ia, swap])?;
        let y = code.calc("selp.f32", &[a, b, swap])?;
        let iy = code.calc("selp.u32", &[ia, ib, swap])?;
        code.store("st.shared.f32", pa, x)?;
        code.store("st.shared.u32", pia, ix)?;
        code.store("st.shared.f32", pb, y)?;
        code.store("st.shared.u32", pib, iy)?;
        Ok((
            values,
            indices,
            BitonicLayer {
                width,
                stride,
                mask,
            },
        ))
    }
    pub(super) fn bitonic(
        &mut self,
        entry: &PtxEntry,
        pc: &mut usize,
        k: u32,
    ) -> Result<LargeTopKCert, String> {
        let mut code = Stream {
            code: &entry.stmts,
            pc: *pc,
        };
        let block = self.launch.block_threads();
        let mut layers = vec![];
        let mut regions = None;
        let mut n = 0;
        while matches!(code.code.get(code.pc),Some(PtxStmt::Inst(i)) if i.opcode=="shr") {
            let mut chunk = 0;
            let mut layer: Option<BitonicLayer> = None;
            while code.peek()?.opcode != "bar" {
                if chunk >= 8192 / block {
                    return Err("excess comparators".into());
                }
                let (v, i, l) = self.comparator(&mut code, block, chunk)?;
                if layer
                    .as_ref()
                    .is_some_and(|t| t.width != l.width || t.stride != l.stride)
                    || regions
                        .as_ref()
                        .is_some_and(|r| r != &(v.clone(), i.clone()))
                {
                    return Err("inconsistent compare/exchange layer".into());
                }
                regions = Some((v, i));
                layer = Some(l);
                chunk += 1;
            }
            let barrier = code.take("bar.sync")?;
            if barrier.operands != [Operand::ImmInt(0)] || n != 0 && n != chunk * block * 2 {
                return Err("incomplete bitonic stage".into());
            }
            n = chunk * block * 2;
            layers.push(layer.ok_or("empty bitonic layer")?);
        }
        let (values, indices) = regions.ok_or("missing compare/exchanges")?;
        if n > 8192 || k == 0 || k > n || values == indices {
            return Err("invalid bitonic network".into());
        }
        let lanes = if entry
            .stmts
            .iter()
            .any(|s| matches!(s,PtxStmt::Inst(i) if i.opcode=="shfl"))
        {
            32
        } else {
            block
        };
        for start in (0..n).step_by(lanes as usize) {
            let rank = Index::var(LANE, lanes.into()).plus(start.into())?;
            let key = rank.scale(4)?;
            let mut get = |s: &String| -> Result<X, String> {
                let data = self
                    .pending
                    .remove(&(s.clone(), key.clone()))
                    .ok_or("missing bitonic input")?;
                if data.len() != 1 {
                    return Err("packed bitonic input".into());
                }
                Ok(data[0].clone())
            };
            if get(&indices)?.index()? != &rank {
                return Err("wrong original index".into());
            }
            self.stores.push(Store {
                buffer: SORT_INPUT,
                site: code.pc as u32,
                index: rank,
                value: get(&values)?,
                guards: vec![],
            });
        }
        if !self.pending.is_empty() {
            return Err("unaccounted sorting inputs".into());
        }
        self.sorted.insert(values, (SELECTED_VALUE, k));
        self.sorted.insert(indices, (SELECTED_INDEX, k));
        *pc = code.pc;
        Ok(LargeTopKCert {
            n_inputs: n,
            k,
            min_index_ties: true,
            output_indices: (0..k).collect(),
            plan: SelectionPlan::Bitonic { layers },
        })
    }
}

impl<'a> Stream<'a> {
    fn branch(&mut self, guard: Option<&Operand>) -> Result<&'a str, String> {
        let Some(PtxStmt::Inst(i)) = self.code.get(self.pc) else {
            return Err("missing selection branch".into());
        };
        let [Operand::Ident(name)] = i.operands.as_slice() else {
            return Err("missing selection target".into());
        };
        let matches = match (&i.guard, guard) {
            (None, None) => true,
            (Some(g), Some(Operand::Reg(p))) => g.negated && &g.pred_reg == p,
            _ => false,
        };
        if i.opcode != "bra" || !matches {
            return Err(format!("ptx:{} wrong selection branch", i.line));
        }
        self.pc += 1;
        Ok(name)
    }
    fn label(&mut self) -> Result<&'a str, String> {
        let Some(PtxStmt::Label { name, .. }) = self.code.get(self.pc) else {
            return Err("missing selection label".into());
        };
        self.pc += 1;
        Ok(name)
    }
    fn start(
        &mut self,
        s: &State<'_>,
        bound: &Index,
    ) -> Result<(&'a Operand, &'a str, &'a str), String> {
        let head = self.label()?;
        let [p, c, n] = self.take("setp.lt.u32")?.operands.as_slice() else {
            return Err("missing selection range".into());
        };
        if s.read(c)?.offset()?.fixed()? != 0 || s.read(n)?.offset()? != *bound {
            return Err("selection range mismatch".into());
        }
        Ok((c, head, self.branch(Some(p))?))
    }
    fn finish(&mut self, c: &Operand, head: &str, end: &str) -> Result<u32, String> {
        let [d, x, step] = self.take("add.u32")?.operands.as_slice() else {
            return Err("selection increment".into());
        };
        if c != d || c != x || self.branch(None)? != head || self.label()? != end {
            return Err("selection backedge mismatch".into());
        }
        imm(step)
    }
    fn execute(&mut self, s: &mut State<'_>, ops: &[&str]) -> Result<(), String> {
        for op in ops {
            s.step(self.take(op)?)?;
        }
        Ok(())
    }
    fn winners(
        &mut self,
        mut v: &'a Operand,
        mut index: &'a Operand,
    ) -> Result<(&'a Operand, &'a Operand, Vec<u32>), String> {
        let mut steps = vec![];
        while self.peek()?.opcode == "shfl" {
            let [_, _, delta, _, _] = self.peek()?.operands.as_slice() else {
                return Err("invalid shuffle operands".into());
            };
            steps.push(imm(delta)?);
            let mut shuffle = |x| {
                self.calc(
                    "shfl.sync.bfly.b32",
                    &[x, delta, &Operand::ImmInt(31), &Operand::ImmInt(4294967295)],
                )
            };
            let a = shuffle(v)?;
            let b = shuffle(index)?;
            let gt = self.calc("setp.gt.f32", &[a, v])?;
            let eq = self.calc("setp.eq.f32", &[a, v])?;
            let low = self.calc("min.u32", &[index, b])?;
            let tie = self.calc("selp.u32", &[low, index, eq])?;
            index = self.calc("selp.u32", &[b, tie, gt])?;
            v = self.calc("max.f32", &[v, a])?;
        }
        Ok((v, index, steps))
    }
}
impl State<'_> {
    pub(super) fn scan_selection(
        &mut self,
        entry: &PtxEntry,
        pc: &mut usize,
        input: &str,
        k: u32,
    ) -> Result<LargeTopKCert, String> {
        let mut code = Stream {
            code: &entry.stmts,
            pc: *pc,
        };
        let (id, param) = self
            .spec
            .params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name() == input)
            .ok_or("selection input must be a buffer")?;
        let ParamSpec::Buffer {
            shape,
            dtype,
            value_range,
            ..
        } = param
        else {
            return Err("expected selection input buffer".into());
        };
        let width = shape.get(1).ok_or("selection matrix required")?;
        let n = dimension(self.spec, width)?;
        let block = self.launch.block_threads();
        let (iv, head, end) = code.start(self, &n)?;
        let rank = Index::var(10, 0);
        self.write(iv, Reg::value(idx(rank.clone())))?;
        let mut pos = rank.clone();
        let (plan, n_inputs) = if k == 1 {
            if *dtype != SpecDType::Bf16
                || !value_range
                    .as_ref()
                    .is_some_and(|v| v.min > f64::from(f32::MIN))
            {
                return Err("unbounded argmax sentinel".into());
            }
            let n_inputs = u32::try_from(n.fixed()?).map_err(|_| "invalid argmax width")?;
            let tid = self.reg("%tid.x")?.offset()?;
            let [_, _, thread] = code.peek()?.operands.as_slice() else {
                return Err("argmax missing thread".into());
            };
            if self.read(thread)?.offset()? != tid {
                return Err("argmax thread mismatch".into());
            }
            let col = code.calc("add.u32", &[iv, thread])?;
            pos = rank.add(&tid)?;
            self.write(col, Reg::value(idx(pos.clone())))?;
            code.execute(self, &["mul.wide.u32", "mad.wide.u32", "add.u64"])?;
            let (raw, p) = code.load("ld.global.b16")?;
            self.selection_input(id as u32, p, pos, 2)?;
            let score = code.calc("cvt.f32.bf16", &[raw])?;
            let [gt, x, best] = code.take("setp.gt.f32")?.operands.as_slice() else {
                return Err("argmax comparison".into());
            };
            let [index, c, prev, pred] = code.take("selp.u32")?.operands.as_slice() else {
                return Err("argmax index".into());
            };
            if score != x
                || c != col
                || index != prev
                || pred != gt
                || self.read(best)?.scalar()?.number() != Some(f64::from(f32::MIN))
            {
                return Err("disconnected argmax scan".into());
            }
            let max = code.calc("max.f32", &[best, x])?;
            if code.calc("mov.f32", &[max])? != best {
                return Err("missing running maximum".into());
            }
            let scan_stride = code.finish(iv, head, end)?;
            let (value, index, lane_steps) = code.winners(best, index)?;
            code.execute(self, &["mov.u32", "shr.u32", "mov.u32", "mov.u32"])?;
            let [writer, lane, Operand::ImmInt(0)] = code.take("setp.eq.u32")?.operands.as_slice()
            else {
                return Err("warp winner writer".into());
            };
            if self.read(lane)?.offset()? != Index::var(LANE, 32) {
                return Err("argmax warp lane".into());
            }
            let done = code.branch(Some(writer))?;
            code.execute(self, &["mul.lo.u32", "add.u32", "add.u32"])?;
            let mut write = |op, data| -> Result<Space, String> {
                let [addr, v] = code.take(op)?.operands.as_slice() else {
                    return Err("missing winner store".into());
                };
                let (space, offset) = self.address(addr)?;
                if v != data
                    || !matches!(space, Space::Shared(_))
                    || offset != Index::var(WARP, i64::from(block / 32)).scale(4)?
                {
                    return Err("invalid warp winner slot".into());
                }
                Ok(space)
            };
            let vs = write("st.shared.f32", value)?;
            let ids = write("st.shared.u32", index)?;
            if vs == ids
                || code.label()? != done
                || code.take("bar.sync")?.operands != [Operand::ImmInt(0)]
            {
                return Err("missing winner barrier".into());
            }
            code.execute(self, &["and.b32", "mul.lo.u32", "add.u32", "add.u32"])?;
            let (v, p) = code.load("ld.shared.f32")?;
            let (idx, q) = code.load("ld.shared.u32")?;
            let slot = Index::var(LANE, 32)
                .split(i64::from(block / 32))?
                .1
                .scale(4)?;
            if self.address(p)? != (vs, slot.clone()) || self.address(q)? != (ids, slot) {
                return Err("wrong warp winner read".into());
            }
            let (_, result, warp_steps) = code.winners(v, idx)?;
            self.write(
                result,
                Reg::value(super::idx(Index::load(
                    SELECTED_INDEX,
                    self.reg("%ctaid.x")?.offset()?,
                ))),
            )?;
            (
                SelectionPlan::Tournament {
                    block,
                    scan_stride,
                    lane_steps,
                    warp_steps,
                },
                n_inputs,
            )
        } else {
            let bounds = self
                .spec
                .dims
                .get(width)
                .ok_or("unbounded insertion width")?;
            if *dtype != SpecDType::F32 || block != k || bounds.min.unwrap_or(0) < k.into() {
                return Err("invalid insertion geometry".into());
            }
            let n_inputs = bounds
                .max
                .and_then(|v| u32::try_from(v).ok())
                .ok_or("insertion width overflow")?;
            code.execute(self, &["mul.wide.u32", "add.u64"])?;
            let (score, p) = code.load("ld.global.f32")?;
            self.selection_input(id as u32, p, pos, 4)?;
            code.execute(self, &["mov.u32"])?;
            let (j, inner, exit) = code.start(self, &Index::num(k.into()))?;
            let [base, slot] = code.take("mov.u32")?.operands.as_slice() else {
                return Err("missing last slot".into());
            };
            let first_slot = imm(slot)?;
            let r = code.calc("sub.u32", &[base, j])?;
            let target = Index::var(11, k.into());
            self.write(r, Reg::value(idx(target.clone())))?;
            code.execute(self, &["mad.lo.u32", "mad.lo.u32"])?;
            let (v, pv) = code.load("ld.shared.f32")?;
            let (i, pi) = code.load("ld.shared.u32")?;
            let region = |p: &Operand, initial: f64| -> Result<String, String> {
                let (Space::Shared(s), off) = self.address(p)? else {
                    return Err("missing insertion array".into());
                };
                let init = self
                    .shared
                    .get(&(s.clone(), Index::var(LANE, block.into()).scale(4)?));
                if off != target.scale(4)?
                    || init.and_then(|d| d.first()).and_then(|x| x.number()) != Some(initial)
                {
                    return Err("bad insertion initialization".into());
                }
                Ok(s)
            };
            let values = region(pv, f64::NEG_INFINITY)?;
            let indices = region(pi, 0.0)?;
            let gt = code.calc("setp.gt.f32", &[score, v])?;
            let not_better = code.branch(Some(gt))?;
            let ne = code.calc("setp.ne.u32", &[j, &Operand::ImmInt(0)])?;
            let last = code.branch(Some(ne))?;
            code.execute(self, &["add.u32", "add.u32"])?;
            for (op, s, d) in [
                ("st.shared.f32", values, v),
                ("st.shared.u32", indices.clone(), i),
            ] {
                let [a, b] = code.take(op)?.operands.as_slice() else {
                    return Err("missing insertion shift".into());
                };
                if b != d || self.address(a)? != (Space::Shared(s), target.plus(1)?.scale(4)?) {
                    return Err("bad insertion shift".into());
                }
            }
            if code.label()? != last {
                return Err("wrong insertion boundary".into());
            }
            code.store("st.shared.f32", pv, score)?;
            code.store("st.shared.u32", pi, iv)?;
            if code.label()? != not_better {
                return Err("unconditional insertion".into());
            }
            let shift = code.finish(j, inner, exit)?;
            let input_step = code.finish(iv, head, end)?;
            self.sorted.insert(indices, (SELECTED_INDEX, k));
            code.execute(self, &["mov.u32"])?;
            let (wire, loop_head, loop_end) = code.start(self, &Index::num(k.into()))?;
            self.write(wire, Reg::value(idx(target)))?;
            code.execute(
                self,
                &[
                    "mad.lo.u32",
                    "ld.shared.u32",
                    "mul.wide.u32",
                    "mad.wide.u32",
                    "add.u64",
                    "st.global.u32",
                ],
            )?;
            if code.finish(wire, loop_head, loop_end)? != 1 {
                return Err("incomplete insertion outputs".into());
            }
            (
                SelectionPlan::Insertion {
                    first_slot,
                    shift,
                    input_step,
                },
                n_inputs,
            )
        };
        *pc = code.pc;
        Ok(LargeTopKCert {
            n_inputs,
            k,
            min_index_ties: true,
            output_indices: (0..k).collect(),
            plan,
        })
    }
    fn selection_input(&self, id: u32, p: &Operand, pos: Index, bytes: i64) -> Result<(), String> {
        let ParamSpec::Buffer { shape, .. } = &self.spec.params[id as usize] else {
            return Err("scalar selection".into());
        };
        let row = self.reg("%ctaid.x")?.offset()?;
        let expected = row
            .mul(&dimension(self.spec, &shape[1])?)?
            .add(&pos)?
            .scale(bytes)?;
        if self.address(p)? != (Space::Global(id), expected) {
            return Err("selection input mismatch".into());
        }
        Ok(())
    }
}
