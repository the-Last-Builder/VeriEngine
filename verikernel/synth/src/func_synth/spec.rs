//! Independently project the tensor DAG at a store's output coordinate. Inputs are
//! resolved before binding the output name so in-place updates see the original input.
use super::*;
use verikernel_certified::func_dag::{SpecializedCert, TopKNetworkCert};
use verikernel_spec_io::ScatterMode;

struct Tensor<'a> {
    op: Option<&'a MathOp>,
    args: Vec<usize>,
    shape: Vec<Index>,
    row: bool,
}

pub(super) struct Dag<'a> {
    spec: &'a OpSpec,
    nodes: Vec<Tensor<'a>>,
    names: BTreeMap<&'a str, usize>,
}

fn broadcast(inputs: &[(&[Index], bool)]) -> Vec<Index> {
    let rank = inputs.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    let mut shape = vec![Index::num(1); rank];
    for &(s, row) in inputs {
        let start = if row && rank == 2 { 0 } else { rank - s.len() };
        for (out, x) in shape[start..].iter_mut().zip(s) {
            if x.constant() != Some(1) {
                *out = x.clone();
            }
        }
    }
    shape
}
fn project(c: &[Index], s: &[Index], row: bool) -> Result<Vec<Index>, String> {
    let start = if row && c.len() == 2 {
        0
    } else {
        c.len().checked_sub(s.len()).ok_or("broadcast rank")?
    };
    Ok(c[start..]
        .iter()
        .zip(s)
        .map(|(a, d)| {
            if d.constant() == Some(1) {
                Index::default()
            } else {
                a.clone()
            }
        })
        .collect())
}

impl<'a> Dag<'a> {
    pub fn new(spec: &'a OpSpec) -> Result<Self, String> {
        let mut nodes = Vec::new();
        let mut names = BTreeMap::new();
        let dims = |s: &[String]| {
            s.iter()
                .map(|x| dimension(spec, x))
                .collect::<Result<Vec<_>, _>>()
        };
        for p in &spec.params {
            let shape = match p {
                ParamSpec::Buffer { shape, .. } => dims(shape)?,
                _ => vec![Index::num(1)],
            };
            names.insert(p.name(), nodes.len());
            nodes.push(Tensor {
                op: None,
                args: vec![],
                shape,
                row: false,
            });
        }
        for op in &spec.math {
            let args = op
                .input_names()
                .into_iter()
                .map(|n| {
                    names
                        .get(n)
                        .copied()
                        .ok_or_else(|| format!("missing tensor `{n}`"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let arg = |i: usize| &nodes[args[i]];
            let a = &arg(0).shape;
            let mut row = false;
            let shape = match op {
                MathOp::Pointwise { .. } => {
                    let inputs = args
                        .iter()
                        .map(|&i| (nodes[i].shape.as_slice(), nodes[i].row))
                        .collect::<Vec<_>>();
                    let s = broadcast(&inputs);
                    row = s.len() == 1 && inputs.iter().any(|(_, r)| *r);
                    s
                }
                MathOp::Reduce { axis, keepdims, .. } => {
                    let mut s = a.clone();
                    let ax = normalize_axis(axis.unwrap_or(-1), s.len())?;
                    if *keepdims || s.len() == 1 {
                        s[ax] = Index::num(1);
                    } else {
                        row = axis.is_none() && s.len() == 2;
                        s.remove(ax);
                    }
                    s
                }
                MathOp::Reshape { shape, .. } => dims(shape)?,
                MathOp::Slice {
                    axis, start, end, ..
                } => {
                    let mut s = a.clone();
                    s[normalize_axis(*axis, a.len())?] =
                        dimension(spec, end)?.add(&dimension(spec, start)?.scale(-1)?)?;
                    s
                }
                MathOp::Transpose { perm, .. } => perm.iter().map(|&i| a[i].clone()).collect(),
                MathOp::Concat { axis, .. } => {
                    let mut s = a.clone();
                    let ax = normalize_axis(*axis, s.len())?;
                    for &i in &args[1..] {
                        s[ax] = s[ax].add(&nodes[i].shape[ax])?;
                    }
                    s
                }
                MathOp::Gather {
                    axis, batch_dims, ..
                } => {
                    let ax = normalize_axis(axis.unwrap_or(0), a.len())?;
                    let mut s = a[..ax].to_vec();
                    s.extend_from_slice(&arg(1).shape[*batch_dims..]);
                    s.extend_from_slice(&a[ax + 1..]);
                    s
                }
                MathOp::Scatter { .. } => a.clone(),
                MathOp::Contract {
                    transpose_rhs,
                    lhs_index: None,
                    rhs_index: None,
                    ..
                } => {
                    let b = &arg(1).shape;
                    if a.len() < 2 || b.len() < 2 {
                        return Err("contraction requires matrices".into());
                    }
                    let mut s =
                        broadcast(&[(&a[..a.len() - 2], false), (&b[..b.len() - 2], false)]);
                    s.push(a[a.len() - 2].clone());
                    s.push(b[b.len() - 1 - usize::from(*transpose_rhs)].clone());
                    s
                }
                MathOp::TopK {
                    axis,
                    k,
                    out_values: Some(_),
                    out_indices: None,
                    ..
                } if a.len() == 1
                    && matches!(a[normalize_axis(*axis, a.len())?].constant(), Some(1..=16)) =>
                {
                    vec![dimension(spec, k)?]
                }
                MathOp::TopK {
                    axis,
                    k,
                    largest: true,
                    out_indices: Some(name),
                    out_values,
                    ..
                } if a.len() == 2 && normalize_axis(*axis, 2)? == 1 => {
                    let mut s = a.clone();
                    s[1] = dimension(spec, k)?;
                    if out_values.is_some() {
                        names.insert(name, nodes.len());
                        nodes.push(Tensor {
                            op: Some(op),
                            args: args.clone(),
                            shape: s.clone(),
                            row: false,
                        });
                    }
                    s
                }
                MathOp::TopK { .. } => return Err("unsupported TopK geometry".into()),
                MathOp::Attention { .. } => {
                    return Err(
                        "paged attention: tile score/value and mask bindings unavailable".into(),
                    );
                }
                MathOp::ChunkedWy { .. } => {
                    return Err(
                        "chunked WY: persistent state and fragment bindings unavailable".into(),
                    );
                }
                MathOp::CausalConv1d { .. } => {
                    return Err("causal convolution: rolling state updates unavailable".into());
                }
                MathOp::Contract { .. } => {
                    return Err("indexed contraction: unresolved operand slice".into());
                }
                MathOp::Quantize { .. } | MathOp::Dequant { .. } => {
                    return Err("block quantization has no exact scalar operator".into());
                }
            };
            for name in op.output_names() {
                if !matches!(op,MathOp::TopK{out_values:Some(_),out_indices:Some(i),..} if i==name)
                {
                    names.insert(name, nodes.len());
                }
            }
            nodes.push(Tensor {
                op: Some(op),
                args,
                shape,
                row,
            });
        }
        Ok(Self { spec, nodes, names })
    }

    /// Recover the comparator order from max/min dataflow, not from a reference
    /// sorting algorithm. Reject stale fan-out or re-use of a consumed wire.
    pub fn topk(&self, actual: &[lift::Store]) -> Result<Option<SpecializedCert>, String> {
        let Some(MathOp::TopK {
            out_values: Some(out),
            out_indices: None,
            largest,
            ..
        }) = self.spec.math.last()
        else {
            return Ok(None);
        };
        let top = &self.nodes[self.names[out.as_str()]];
        let input = top.args[0];
        let n = self.nodes[input].shape[0].fixed()?;
        let k = top.shape[0].fixed()?;
        if !(1..=16).contains(&n) || !(1..=n).contains(&k) {
            return Err("unsupported TopK network shape".into());
        }
        let mut projections = BTreeMap::new();
        for store in actual {
            if self.spec.params[store.buffer as usize].name() != out
                || projections
                    .insert(store.index.fixed()?, &store.value)
                    .is_some()
            {
                return Err("ambiguous network output binding".into());
            }
        }
        if projections.keys().copied().ne(0..k)
            || self.spec.params.iter().any(|p| {
                matches!(
                    p,
                    ParamSpec::Buffer {
                        access: BufferAccess::Out | BufferAccess::InOut,
                        ..
                    }
                ) && p.name() != out
            })
        {
            return Err("incomplete network outputs".into());
        }
        let mut wires = (0..n)
            .map(|i| self.at(input, &[Index::num(i)], &mut 10000))
            .collect::<Result<Vec<_>, _>>()?;
        let mut network = TopKNetworkCert {
            n_inputs: n as u32,
            k: k as u32,
            largest: *largest,
            comparators: vec![],
            output_indices: vec![],
        };
        fn trace(x: &X, wires: &mut [X], net: &mut TopKNetworkCert) -> Result<usize, String> {
            if let Some(i) = wires.iter().position(|v| v == x) {
                return Ok(i);
            }
            let Node::Binary(op @ (B::Max | B::Min), a, b) = &**x else {
                return Err("unresolved network input".into());
            };
            let i = trace(a, wires, net)?;
            let j = trace(b, wires, net)?;
            if i == j || wires[i] != *a || wires[j] != *b {
                return Err("stale network input".into());
            }
            let other = if *op == B::Max { B::Min } else { B::Max };
            wires[i] = x.clone();
            wires[j] = bin(other, a.clone(), b.clone());
            let (first, second) = if (*op == B::Max) == net.largest {
                (i, j)
            } else {
                (j, i)
            };
            net.comparators.push((first as u32, second as u32));
            Ok(i)
        }
        for &x in projections.values() {
            trace(x, &mut wires, &mut network)?;
        }
        for x in projections.into_values() {
            network.output_indices.push(
                wires
                    .iter()
                    .position(|v| v == x)
                    .ok_or("network output overwritten")? as u32,
            );
        }
        Ok(Some(SpecializedCert::TopKNetwork(network)))
    }

    pub fn check_selection(&self, specialized: &[SpecializedCert]) -> Result<(), String> {
        use verikernel_certified::func_dag::SelectionPlan;
        let mut networks = specialized.iter().filter_map(|row| match row {
            SpecializedCert::LargeTopK(c) => Some(c),
            _ => None,
        });
        for op in &self.spec.math {
            if let MathOp::TopK {
                input,
                out_indices: Some(_),
                k,
                ..
            } = op
            {
                let c = networks.next().ok_or("missing selected wire producer")?;
                let shape = &self.nodes[*self
                    .names
                    .get(input.as_str())
                    .ok_or("missing selection input")?]
                .shape;
                if shape.len() != 2
                    || dimension(self.spec, k)?.fixed()? != i64::from(c.k)
                    || !matches!(c.plan, SelectionPlan::Insertion { .. })
                        && shape[1].fixed()? != i64::from(c.n_inputs)
                {
                    return Err("selection input extent mismatch".into());
                }
            }
        }
        if networks.next().is_some() {
            return Err("unbound selection plan".into());
        }
        Ok(())
    }
    pub fn sort_input(&self, rank: &Index) -> Result<X, String> {
        let t = self
            .nodes
            .iter()
            .find(|t| matches!(t.op, Some(MathOp::TopK { .. })))
            .ok_or("no TopK input")?;
        let id = t.args[0];
        let shape = &self.nodes[id].shape;
        if shape.len() != 2 {
            return Err("TopK requires a matrix".into());
        }
        self.at(
            id,
            &[
                Index::var(0, shape[0].constant().unwrap_or(0)),
                rank.clone(),
            ],
            &mut 100_000,
        )
    }
    pub fn output(&self, name: &str, index: &Index) -> Result<X, String> {
        let id = *self.names.get(name).ok_or("output has no binding")?;
        if self.nodes[id].op.is_none() {
            return Err(format!("no producer of `{name}`"));
        }
        let coords = index.unflatten(&self.nodes[id].shape)?;
        self.at(id, &coords, &mut 100_000)
    }

    fn at(&self, id: usize, c: &[Index], budget: &mut usize) -> Result<X, String> {
        *budget = budget
            .checked_sub(1)
            .ok_or("tensor projection expansion limit")?;
        let t = &self.nodes[id];
        if c.len() != t.shape.len() {
            return Err("invalid tensor projection rank".into());
        }
        let Some(op) = t.op else {
            return Ok(idx(match &self.spec.params[id] {
                ParamSpec::Buffer { .. } => Index::load(id as u32, Index::flatten(c, &t.shape)?),
                ParamSpec::Scalar {
                    binds_dim: Some(s), ..
                } => dimension(self.spec, s)?,
                _ => Index::var(PARAM + id as u32, 0),
            }));
        };
        let shape = |i: usize| &self.nodes[t.args[i]].shape;
        let mut at = |i: usize, coords: &[Index]| self.at(t.args[i], coords, budget);
        let a = shape(0);
        let var = PARAM + id as u32;
        match op {
            MathOp::Pointwise {
                func, const_f64, ..
            } => {
                let mut xs = vec![];
                for (i, &j) in t.args.iter().enumerate() {
                    xs.push(at(i, &project(c, shape(i), self.nodes[j].row)?)?);
                }
                pointwise(self.spec, *func, &xs, *const_f64)
            }
            MathOp::TopK {
                out_indices: Some(name),
                ..
            } => {
                let buffer = if self.names[name.as_str()] == id {
                    SELECTED_INDEX
                } else {
                    SELECTED_VALUE
                };
                Ok(idx(Index::load(buffer, Index::flatten(c, &t.shape)?)))
            }
            MathOp::Reshape { .. } => {
                // An untouched suffix may contain an indirect coordinate with
                // no static interval. Do not flatten it into an opaque quotient.
                let suffix = a
                    .iter()
                    .rev()
                    .zip(t.shape.iter().rev())
                    .take_while(|(x, y)| x == y)
                    .count();
                let cut = c.len() - suffix;
                let mut coords = Index::flatten(&c[..cut], &t.shape[..cut])?
                    .unflatten(&a[..a.len() - suffix])?;
                coords.extend_from_slice(&c[cut..]);
                at(0, &coords)
            }
            MathOp::Slice { axis, start, .. } => {
                let ax = normalize_axis(*axis, c.len())?;
                let mut src = c.to_vec();
                src[ax] = src[ax].add(&dimension(self.spec, start)?)?;
                at(0, &src)
            }
            MathOp::Transpose { perm, .. } => {
                let mut src = c.to_vec();
                for (i, &j) in perm.iter().enumerate() {
                    src[j] = c[i].clone();
                }
                at(0, &src)
            }
            MathOp::Concat { axis, .. } => {
                let ax = normalize_axis(*axis, c.len())?;
                let mut src = c.to_vec();
                if t.args.iter().all(|j| *j == t.args[0])
                    && let Some(d) = a[ax].constant()
                {
                    src[ax] = src[ax].split(d)?.1;
                    return at(0, &src);
                }
                if t.args.len() == 2
                    && a[ax] == shape(1)[ax]
                    && let Some(d) = a[ax].constant()
                {
                    let (which, within) = src[ax].split(d)?;
                    if matches!(which.single(), Some(Term::Var(_, 2))) {
                        src[ax] = within;
                        return Ok(select(idx(which), at(1, &src)?, at(0, &src)?));
                    }
                }
                let mut choices = vec![];
                for i in 0..t.args.len() {
                    let width = &shape(i)[ax];
                    let next = src[ax].add(&width.scale(-1)?)?;
                    let range = next.bounds();
                    if i + 1 == t.args.len() || range.is_some_and(|(_, hi)| hi < 0) {
                        let mut out = at(i, &src)?;
                        for (cond, x) in choices.into_iter().rev() {
                            out = select(cond, x, out);
                        }
                        return Ok(out);
                    }
                    if !range.is_some_and(|(lo, _)| lo >= 0) {
                        choices.push((
                            cmp(1, idx(src[ax].clone()), idx(width.clone())),
                            at(i, &src)?,
                        ));
                    }
                    src[ax] = next;
                }
                Err("empty concat".into())
            }
            MathOp::Gather {
                axis, batch_dims, ..
            } => {
                let ax = normalize_axis(axis.unwrap_or(0), a.len())?;
                let end = ax + shape(1).len() - batch_dims;
                let mut coords = c[..*batch_dims].to_vec();
                coords.extend_from_slice(&c[ax..end]);
                let selected = at(1, &coords)?;
                let mut src = c[..ax].to_vec();
                src.push(selected.index()?.clone());
                src.extend_from_slice(&c[end..]);
                at(0, &src)
            }
            MathOp::Scatter {
                axis,
                batch_dims,
                mode: ScatterMode::Write,
                ..
            } => {
                let ax = normalize_axis(*axis, c.len())?;
                let Some(Term::Load(i, pos)) = c[ax].single() else {
                    return Err("scatter destination is not an indirect index".into());
                };
                if *i as usize != t.args[1] {
                    return Err("scatter destination index buffer mismatch".into());
                }
                let coords = pos.unflatten(shape(1))?;
                if coords[..*batch_dims] != c[..*batch_dims] {
                    return Err("scatter batch mismatch".into());
                }
                let mut src = c[..ax].to_vec();
                src.extend_from_slice(&coords[*batch_dims..]);
                src.extend_from_slice(&c[ax + 1..]);
                at(2, &src)
            }
            MathOp::Reduce {
                axis,
                kind,
                keepdims,
                eps,
                ..
            } => {
                let ax = normalize_axis(axis.unwrap_or(-1), a.len())?;
                let n = a[ax].fixed()?;
                let mut src = c.to_vec();
                let k = Index::var(var, n);
                if *keepdims || a.len() == 1 {
                    src[ax] = k;
                } else {
                    src.insert(ax, k);
                }
                let elem = at(0, &src)?;
                let (op, body) = match kind {
                    ReduceKind::Sum => (B::Add, elem),
                    ReduceKind::Max => (B::Max, elem),
                    ReduceKind::Min => (B::Min, elem),
                    ReduceKind::AbsMax => (B::Max, un(U::Abs, elem)),
                    ReduceKind::MeanSq => (B::Add, bin(B::Mul, elem.clone(), elem)),
                };
                let sum = reduce(op, var, n, body)?;
                if *kind == ReduceKind::MeanSq {
                    let mean = if n > 0 && (n as u64).is_power_of_two() {
                        bin(B::Mul, sum, lit(1.0 / n as f64))
                    } else {
                        bin(B::Div, sum, idx(Index::num(n)))
                    };
                    Ok(bin(B::Add, mean, lit(eps.unwrap_or(0.0))))
                } else {
                    Ok(sum)
                }
            }
            MathOp::Contract { transpose_rhs, .. } => {
                let b = shape(1);
                let batch = &c[..c.len() - 2];
                let mut lhs = project(batch, &a[..a.len() - 2], false)?;
                let mut rhs = project(batch, &b[..b.len() - 2], false)?;
                let n = a[a.len() - 1].fixed()?;
                let k = Index::var(var, n);
                lhs.extend([c[c.len() - 2].clone(), k.clone()]);
                let col = c[c.len() - 1].clone();
                rhs.extend(if *transpose_rhs { [col, k] } else { [k, col] });
                // Keep contiguous dot products symbolic so K fragments can use a loop
                // invariant. For small permuted slices, fold before quotient operators
                // become opaque to the mathematical checker.
                let x = at(0, &lhs)?;
                let y = at(1, &rhs)?;
                let contiguous = |x: &X| -> Result<bool, String> {
                    let Node::Idx(i) = &**x else { return Ok(false) };
                    let Some(Term::Load(_, pos)) = i.single() else {
                        return Ok(false);
                    };
                    Ok(pos.bind(var, &Index::var(var, n).plus(1)?)? == pos.plus(1)?)
                };
                if (17..=64).contains(&n)
                    && (matches!(&*x, Node::Select(..))
                        || matches!(&*y, Node::Select(..))
                        || n == 32 && !contiguous(&y)?)
                {
                    // Guard identifiers are indexed by their actual bound lane;
                    // materialize before projecting them to scalar Ite nodes.
                    return finite_fold(B::Add, var, n, bin(B::Mul, x, y));
                }
                let symbolic = n > 16 || (n == 16 && contiguous(&x)? && contiguous(&y)?);
                let term = bin(B::Mul, x, y);
                if symbolic && !term.has_reduction() {
                    Ok(Rc::new(Node::Reduce(
                        B::Add,
                        DOT,
                        n,
                        term.bind(var, &Index::var(DOT, 0))?,
                    )))
                } else {
                    reduce(B::Add, var, n, term)
                }
            }
            _ => Err("unsupported stateful tensor projection".into()),
        }
    }
}

fn reduce(op: B, var: u32, n: i64, body: X) -> Result<X, String> {
    if n == 1 {
        return Ok(body);
    }
    // A partial function (e.g. a reciprocal) is not admissible as a Trans middle
    // expression. For short sums materialize the finite fold directly instead.
    if (2..=16).contains(&n) {
        finite_fold(op, var, n, body)
    } else {
        Ok(Rc::new(Node::Reduce(
            op,
            var,
            n,
            fold::local_fold(&body, op),
        )))
    }
}

fn finite_fold(op: B, var: u32, n: i64, body: X) -> Result<X, String> {
    let mut out = body.bind(var, &Index::num(0))?;
    for i in 1..n {
        out = bin(op, out, body.bind(var, &Index::num(i))?);
    }
    Ok(out)
}
fn pointwise(
    spec: &OpSpec,
    op: PointwiseOp,
    args: &[X],
    constant: Option<f64>,
) -> Result<X, String> {
    use PointwiseOp::*;
    let x = args.first().ok_or("empty pointwise inputs")?.clone();
    let y = || {
        args.get(1)
            .cloned()
            .or_else(|| constant.map(lit))
            .ok_or("missing pointwise operand")
    };
    Ok(match op {
        Add => bin(B::Add, x, y()?),
        Sub => bin(B::Sub, x, y()?),
        Mul => bin(B::Mul, x, y()?),
        Div => bin(B::Div, x, y()?),
        Max => bin(B::Max, x, y()?),
        Min => bin(B::Min, x, y()?),
        Scale => bin(B::Mul, x, lit(f64::from(constant.unwrap_or(1.0) as f32))),
        Rsqrt => un(U::Rsqrt, x),
        Exp => un(U::Exp, x),
        Silu => bin(B::Mul, x.clone(), sigmoid(x)),
        Neg => un(U::Neg, x),
        Abs => un(U::Abs, x),
        Sqrt => un(U::Sqrt, x),
        Log => un(U::Log, x),
        Sin => un(U::Sin, x),
        Cos => un(U::Cos, x),
        Sigmoid => sigmoid(x),
        CastBf16 => cast(spec, 16, x),
        CastF16 => cast(spec, 17, x),
        CastF32 => cast(spec, 32, x),
        CmpEq => cmp(0, x, y()?),
        CmpLt => cmp(1, x, y()?),
        CmpLe => cmp(2, x, y()?),
        Where => {
            let yes = y()?.under(&x, false);
            let no = args
                .get(2)
                .cloned()
                .or_else(|| constant.map(lit))
                .ok_or("missing else operand")?
                .under(&x, true);
            select(x, yes, no)
        }
        FloorDiv | Mod => {
            let d = y()?
                .number()
                .filter(|d| d.fract() == 0.0 && *d > 0.0 && *d <= u32::MAX as f64)
                .ok_or("dynamic integer quotient")?;
            let index = match &*x {
                Node::Binary(B::Add, a, b) => a.index()?.add(b.index()?)?,
                _ => x.index()?.clone(),
            };
            let (q, r) = index.split(d as i64)?;
            idx(if op == Mod { r } else { q })
        }
        Tanh => un(U::OpaqueAbsBounded(0), x),
        Softcap => {
            let cap = lit(constant.unwrap_or(30.0));
            bin(
                B::Mul,
                cap.clone(),
                un(U::OpaqueAbsBounded(0), bin(B::Div, x, cap)),
            )
        }
        Gelu => un(U::OpaqueSigned(0), x),
    })
}

fn sigmoid(x: X) -> X {
    bin(
        B::Div,
        lit(1.0),
        bin(B::Add, lit(1.0), un(U::Exp, un(U::Neg, x))),
    )
}
