//! Reconstruct a fragment from the actual producer for every shared row, including
//! the byte swizzle. The symbolic matrix projection is used only for affine tiles.
use super::*;
use ptx::{DType, MmaDescriptor, MmaKind};

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Tile {
    buffer: u32,
    base: Index,
    stride: i64,
    columns: i64,
    transposed: bool,
    row_limit: Option<Index>,
}
impl Tile {
    fn element(&self, row: &Index, col: &Index) -> Result<X, String> {
        let (row, col) = if self.transposed {
            (col, row)
        } else {
            (row, col)
        };
        let base = self.base.add(&row.scale(self.stride)?)?;
        let elem = idx(Index::load(self.buffer, base.add(col)?));
        if let Some(limit) = &self.row_limit {
            let guard = cmp(1, idx(base.split(self.stride)?.0), idx(limit.clone()));
            Ok(select(guard, elem, lit(0.0)))
        } else {
            Ok(elem)
        }
    }
}

impl State<'_> {
    fn shared_address(
        &self,
        addr: &Operand,
        warp: i64,
        lane: i64,
    ) -> Result<(String, Index), String> {
        let Operand::Mem { base, offset } = addr else {
            return Err("expected shared address".into());
        };
        let eval = |index: &Index| {
            index
                .bind(WARP, &Index::num(warp))?
                .bind(LANE, &Index::num(lane))?
                .fixed()
        };
        let (s, pos) = match self.reg(base)? {
            Reg::Swizzled(s, a, b) => (s, eval(a)? ^ eval(b)?),
            Reg::Ptr(Space::Shared(s), x) => (s, eval(x)?),
            _ => return Err("expected a shared region".into()),
        };
        Ok((s.clone(), Index::num(pos).plus(*offset)?))
    }

    pub(super) fn copy(&mut self, addr: &Operand, data: &[X]) -> Result<(), String> {
        if !self.matrix {
            let (Space::Shared(s), offset) = self.address(addr)? else {
                return Err("copy outside shared memory".into());
            };
            if self.copies.insert((s, offset), data.to_vec()).is_some() {
                return Err("duplicate copy".into());
            }
            return Ok(());
        }
        for t in 0..i64::from(self.launch.block_threads()) {
            let (w, l) = (t / 32, t % 32);
            let key = self.shared_address(addr, w, l)?;
            let values = data
                .iter()
                .map(|v| v.bind(WARP, &Index::num(w))?.bind(LANE, &Index::num(l)))
                .collect::<Result<Vec<_>, _>>()?;
            if self.copies.insert(key, values).is_some() {
                return Err("overlapping async copy rows".into());
            }
        }
        Ok(())
    }

    pub(super) fn ldmatrix(
        &mut self,
        inst: &PtxInst,
        dst: &Operand,
        addr: &Operand,
    ) -> Result<(), String> {
        let Operand::Tuple(ds) = dst else {
            return Err("matrix register tuple required".into());
        };
        if !inst.has_modifier("m8n8")
            || !inst.has_modifier("b16")
            || !matches!(ds.len(), 1 | 2 | 4)
            || !inst.has_modifier(&format!("x{}", ds.len()))
        {
            return Err("unsupported matrix load layout".into());
        }
        let warps = i64::from(self.launch.block_threads() / 32);
        for (part, d) in ds.iter().enumerate() {
            let mut rows = Vec::new();
            for w in 0..warps {
                for r in 0..8 {
                    let key = self.shared_address(addr, w, 8 * part as i64 + r)?;
                    let data = self
                        .shared
                        .get(&key)
                        .ok_or("matrix row has no completed copy")?;
                    let (guard, first) = match data.first().map(|x| &**x) {
                        Some(Node::Select(g, x, y)) if y.number() == Some(0.0) => {
                            (Some(g.clone()), x)
                        }
                        Some(_) => (None, &data[0]),
                        None => return Err("empty matrix row".into()),
                    };
                    let Some(Term::Load(id, base)) = first.index().ok().and_then(Index::single)
                    else {
                        return Err("matrix row is not a global slice".into());
                    };
                    if !matches!(data.len(), 8 | 16) {
                        return Err("incomplete matrix row".into());
                    }
                    for (j, x) in data.iter().enumerate() {
                        let mut expected = idx(Index::load(*id, base.plus(j as i64)?));
                        if let Some(g) = &guard {
                            expected = select(g.clone(), expected, lit(0.0));
                        }
                        if x != &expected {
                            return Err("noncontiguous matrix row".into());
                        }
                    }
                    rows.push((*id, base.clone(), data.len() as i64, guard));
                }
            }
            let (buffer, start, columns, first_guard) = rows.first().ok_or("empty tile")?;
            let delta = |j: usize| rows[j].1.add(&start.scale(-1)?)?.fixed();
            let stride = delta(1)?;
            let warp = Index::var(WARP, warps);
            let mut base = start.clone();
            // Each warp-index bit selects a fixed subtile offset. Check the
            // resulting projection against *all* rows, not only basis warps.
            for bit in [1, 2, 4, 8, 16] {
                if bit >= warps {
                    break;
                }
                let flag = warp.split(bit)?.0.split(2)?.1;
                base = base.add(&flag.scale(delta(8 * bit as usize)?)?)?;
            }
            let row_limit = if first_guard.is_some() {
                let ParamSpec::Buffer { shape, .. } = &self.spec.params[*buffer as usize] else {
                    return Err("matrix input shape".into());
                };
                if shape.len() != 2 || dimension(self.spec, &shape[1])?.constant() != Some(stride) {
                    return Err("masked matrix stride".into());
                }
                Some(dimension(self.spec, &shape[0])?)
            } else {
                None
            };
            for (j, (id, pos, width, guard)) in rows.iter().enumerate() {
                let row = base
                    .bind(WARP, &Index::num(j as i64 / 8))?
                    .add(&Index::num(j as i64 % 8).scale(stride)?)?;
                let expected = if let Some(limit) = &row_limit {
                    Some(cmp(1, idx(row.split(stride)?.0), idx(limit.clone())))
                } else {
                    None
                };
                if row != *pos || id != buffer || width != columns || *guard != expected {
                    return Err("non-affine matrix fragment".into());
                }
            }
            self.write(
                d,
                Reg::Tile(Tile {
                    buffer: *buffer,
                    row_limit,
                    base,
                    stride,
                    columns: *columns,
                    transposed: inst.has_modifier("trans"),
                }),
            )?;
        }
        Ok(())
    }

    pub(super) fn mma(&self, i: &PtxInst) -> Result<Reg, String> {
        let [
            Operand::Tuple(dst),
            Operand::Tuple(a),
            Operand::Tuple(b),
            Operand::Tuple(c),
        ] = i.operands.as_slice()
        else {
            return Err("incomplete matrix operands".into());
        };
        let desc = MmaDescriptor::parse(i)?;
        let (cols, dtype) = match desc.kind {
            MmaKind::M16N8K16Bf16 => (8, SpecDType::Bf16),
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: false,
                b_is_e5m2: false,
            } => (16, SpecDType::E4m3),
            _ => return Err("unsupported mma format".into()),
        };
        if desc.d_dtype != DType::F32
            || desc.c_dtype != DType::F32
            || (dst.len(), a.len(), b.len(), c.len()) != (4, 4, 2, 4)
        {
            return Err("unsupported mma accumulator".into());
        }
        let tile = |x: &Operand| match self.read(x)? {
            Reg::Tile(t)
                if t.columns == cols
                    && (!t.transposed || cols == 8)
                    && matches!(self.spec.params[t.buffer as usize],ParamSpec::Buffer{dtype:d,..} if d==dtype) =>
            {
                Ok(t)
            }
            _ => Err("operand is not a matching matrix fragment".to_string()),
        };
        let (row, pair) = Index::var(LANE, 32).split(4)?;
        let mut out = vec![];
        for (j, acc) in c.iter().enumerate() {
            let mut sum = self.read(acc)?.scalar()?;
            let col = pair.scale(2)?.plus(j as i64 % 2)?;
            for part in 0..2 {
                let k = Index::var(DOT, 0);
                let x = tile(&a[2 * part + j / 2])?.element(&row, &k)?;
                let y = tile(&b[part])?.element(&col, &k)?;
                let term = bin(B::Mul, x, y);
                sum = match &*sum {
                    Node::Reduce(B::Add, DOT, n, body) if body.bind(DOT, &k.plus(*n)?)? == term => {
                        Rc::new(Node::Reduce(B::Add, DOT, n + cols, body.clone()))
                    }
                    _ if sum.number() == Some(0.0) => {
                        Rc::new(Node::Reduce(B::Add, DOT, cols, term))
                    }
                    _ => return Err("discontinuous K fragments or nonzero mma seed".into()),
                };
            }
            out.push(sum);
        }
        Ok(Reg::Data(out))
    }
}
