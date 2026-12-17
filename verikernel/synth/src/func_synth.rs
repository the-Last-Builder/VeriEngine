//! Untrusted scalar projections of PTX stores and independent projections of `OpSpec`.
//! Replay checks mathematical equations, **not** the decoder, index bindings, execution
//! masks, coverage, races, or floating-point error. A successful batch is not a PTX verifier.
use crate::ptx::{self, Operand, PtxEntry, PtxInst, PtxStmt};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use verikernel_certified::algebra::{
    CoreBinOp as B, CoreRat, CoreUnaryOp as U, TensorExpr as E, dup_expr,
};
use verikernel_certified::func_dag::{
    BatchFuncCert, FuncEquivCert, FuncOp, FuncProof, ReductionTree,
};
use verikernel_spec_io::{
    BufferAccess, LaunchBinding, MathOp, OpSpec, ParamSpec, PointwiseOp, ReduceKind, SpecDType,
    normalize_axis,
};

mod fold;
mod grouped;
mod index;
mod lift;
mod proof;
mod recurrence;
mod spec;
#[cfg(test)]
mod tests;
use index::{Index, LANE, PARAM, Term, WARP, dimension};

#[derive(Debug)]
pub struct SynthesizedFunctional {
    pub cert: BatchFuncCert,
    /// Separate enclosures for real scale literals projected to binary32.
    /// These are never exact steps in a store proof.
    pub binary32_literals: Vec<FuncEquivCert>,
    /// Numerical boundary: weights are packed to BF16 for the value MMA.
    /// The ideal recurrence proof does not certify that rounding error.
    pub pv_weight_pack_sites: Vec<u32>,
    /// Normalized global store sites (one site can write several scalar elements).
    pub output_stores_matched: usize,
}

/// Propose equations and witnesses. The certified checker, not successful
/// synthesis, determines whether the equations and literal enclosures hold.
pub fn synthesize_func_cert(
    text: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<SynthesizedFunctional, String> {
    spec.validate().map_err(|e| e.message)?;
    let module = ptx::parse_ptx(text).map_err(|e| format!("PTX parse: {e:?}"))?;
    if module.target.to_string() != launch.target_sm
        || launch.block.contains(&0)
        || launch.block_threads() > 1024
    {
        return Err("target or thread geometry mismatch".into());
    }
    let mut entries = module.entries.iter().filter(|e| e.name == launch.entry);
    let entry = entries
        .next()
        .ok_or_else(|| format!("missing entry `{}`", launch.entry))?;
    if entries.next().is_some() || entry.reqntid.is_some_and(|b| b != launch.block) {
        return Err("ambiguous entry or block mismatch".into());
    }
    let entry = ptx::normalize::normalize_entry(&module, entry)
        .map_err(|e| e.to_string())?
        .entry;
    ptx::cfg::validate_cfg(&entry).map_err(|e| e.to_string())?;
    if let Some(r) = recurrence::project(&entry, spec, launch)? {
        return Ok(r);
    }
    // A short runtime trip count used as a slice end is a finite family of
    // equations. Replay every admissible length, not just the largest one.
    for op in &spec.math {
        if let MathOp::Slice { end, .. } = op
            && let Some(bounds) = spec.dims.get(end)
            && bounds.eq.is_none()
            && let Some((first, last)) = bounds.admissible_bounds()
            && first >= 1
            && last <= 16
            && spec.math.iter().any(|m| matches!(m, MathOp::Reduce { .. }))
        {
            let mut merged: Option<SynthesizedFunctional> = None;
            let mut fixed = spec.clone();
            for n in (first..=last).step_by(bounds.multiple_of.unwrap_or(1) as usize) {
                fixed.dims.get_mut(end).ok_or("missing reduction bound")?.eq = Some(n);
                let part = project_stores(&entry, &fixed, launch)
                    .map_err(|e| format!("{end}={n}: {e}"))?;
                if let Some(all) = &mut merged {
                    all.cert.stores.extend(part.cert.stores);
                    all.cert.specialized.extend(part.cert.specialized);
                    all.output_stores_matched =
                        all.output_stores_matched.max(part.output_stores_matched);
                } else {
                    merged = Some(part);
                }
            }
            return merged.ok_or_else(|| "empty reduction domain".into());
        }
    }
    project_stores(&entry, spec, launch)
}
fn project_stores(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<SynthesizedFunctional, String> {
    let mut binary32_literals = vec![];
    for (site, op) in spec.math.iter().enumerate() {
        if let MathOp::Pointwise {
            func: PointwiseOp::Scale,
            const_f64: Some(value),
            ..
        } = op
        {
            let projected = f64::from(*value as f32);
            if projected != *value {
                binary32_literals.push(binary32_literal(site as u32, *value)?);
            }
        }
    }
    let dag = spec::Dag::new(spec)?;
    let mut specialized = vec![];
    let actual = lift::stores(entry, spec, launch, &mut specialized)?;
    dag.check_selection(&specialized)?;
    if let Some(network) = dag.topk(&actual)? {
        return Ok(SynthesizedFunctional {
            binary32_literals,
            pv_weight_pack_sites: vec![],
            cert: BatchFuncCert {
                stores: vec![],
                specialized: vec![network],
            },
            output_stores_matched: actual.iter().map(|s| s.site).collect::<BTreeSet<_>>().len(),
        });
    }
    let mut seen = BTreeSet::new();
    let mut sites = BTreeSet::new();
    let mut stores = Vec::new();

    let mut guards = Vec::new();
    let mut budget = 500_000usize;
    for s in actual {
        if s.buffer == SORT_INPUT {
            let target = dag.sort_input(&s.index)?;
            let lhs = fold::compact(&s.value, &target).math(&mut guards, &mut budget)?;
            let rhs = target.math(&mut guards, &mut budget)?;
            let witness = proof::derive(&lhs, &rhs)?;
            stores.push(FuncEquivCert {
                site_id: s.site,
                lhs,
                rhs,
                witness,
            });
            continue;
        }
        let p = &spec.params[s.buffer as usize];
        if !matches!(
            p,
            ParamSpec::Buffer {
                access: BufferAccess::Out | BufferAccess::InOut,
                ..
            }
        ) {
            return Err(format!("store to non-output `{}`", p.name()));
        }
        if let Some(tile) = grouped::project(spec, &s.value)? {
            specialized.push(tile);
        }
        let mut expected = dag.output(p.name(), &s.index)?;
        if !specialized.is_empty() && spec.math.iter().any(|op| matches!(op, MathOp::TopK { .. })) {
            for (g, inverted) in &s.guards {
                expected = expected.under(g, *inverted);
            }
        }
        // The conversion at a typed storage boundary is part of the output
        // projection. Never remove a conversion from an intermediate operand.
        let mut actual = s.value;
        if let ParamSpec::Buffer { dtype, .. } = p {
            match dtype {
                SpecDType::E4m3 => expected = cast(spec, 8, expected),
                SpecDType::U32 if matches!(&*actual, Node::Unary(U::Cast(33), _)) => {
                    expected = cast(spec, 33, expected)
                }
                SpecDType::F32 if matches!(&*expected, Node::Unary(U::Cast(32), _)) => {
                    actual = cast(spec, 32, actual)
                }
                _ => (),
            }
        }
        let lhs = fold::compact(&actual, &expected).math(&mut guards, &mut budget)?;
        let rhs = expected.math(&mut guards, &mut budget)?;
        let witness =
            proof::derive(&lhs, &rhs).map_err(|e| format!("{}:{}: {e}", p.name(), s.site))?;
        sites.insert(s.site);
        seen.insert(p.name());
        stores.push(FuncEquivCert {
            site_id: s.site,
            lhs,
            rhs,
            witness,
        });
    }
    for p in &spec.params {
        if matches!(
            p,
            ParamSpec::Buffer {
                access: BufferAccess::Out | BufferAccess::InOut,
                ..
            }
        ) && !seen.contains(p.name())
        {
            return Err(format!("no store to `{}`", p.name()));
        }
    }
    Ok(SynthesizedFunctional {
        binary32_literals,
        pv_weight_pack_sites: vec![],
        cert: BatchFuncCert {
            stores,
            specialized,
        },
        output_stores_matched: sites.len(),
    })
}

fn int(k: i64) -> E {
    E::Const(CoreRat {
        num: k.into(),
        den: 1,
    })
}
fn unary(op: U, x: E) -> E {
    E::Unary(op, Box::new(x))
}
fn binary(op: B, x: E, y: E) -> E {
    E::Binary(op, Box::new(x), Box::new(y))
}

// Keep expressions shared while following register and tensor fan-out. Only materialize
// a tree when a store actually needs it, with a bounded expansion budget.
const DOT: u32 = 8;
const SORT_INPUT: u32 = u32::MAX - 2;
const SELECTED_VALUE: u32 = u32::MAX - 1;
const SELECTED_INDEX: u32 = u32::MAX;
type X = Rc<Node>;
#[derive(Debug, PartialEq)]
enum Node {
    Idx(Index),
    Literal(f64),
    Unary(U, X),
    Binary(B, X, X),
    Select(X, X, X),
    Reduce(B, u32, i64, X),
    Saturate(X),
    ShiftBits(X),
    Log2(X),
}
fn idx(i: Index) -> X {
    Rc::new(Node::Idx(i))
}
fn lit(v: f64) -> X {
    if v.fract() == 0.0 && v.abs() <= f64::from(u32::MAX) {
        idx(Index::num(v as i64))
    } else {
        Rc::new(Node::Literal(v))
    }
}
fn un(op: U, x: X) -> X {
    Rc::new(Node::Unary(op, x))
}
fn bin(op: B, x: X, y: X) -> X {
    match op {
        B::Add if x.number() == Some(0.0) => y,
        B::Add | B::Sub if y.number() == Some(0.0) => x,
        B::Div if x.number() != Some(1.0) && y.number().is_none() => {
            bin(B::Mul, x, bin(B::Div, lit(1.0), y))
        }
        B::Mul if matches!((x.load_id(),y.load_id()), (Some(a),Some(b)) if a>b) => {
            Rc::new(Node::Binary(op, y, x))
        }
        B::Mul if x.number() == Some(1.0) => y,
        B::Mul if y.number() == Some(1.0) => x,
        B::Mul if x.number() == Some(0.0) || y.number() == Some(0.0) => lit(0.0),
        B::Add if y.number() == Some(1.0) && matches!(&*x, Node::Unary(U::Exp, _)) => {
            Rc::new(Node::Binary(op, y, x))
        }
        _ => Rc::new(Node::Binary(op, x, y)),
    }
}
fn cmp(kind: u32, x: X, y: X) -> X {
    if kind == 1
        && let Ok(q) = x.index()
        && let Some(Term::Quot(n, d)) = q.single()
        && let Ok(limit) = y.index()
        && let Ok(bound) = limit.scale(*d)
    {
        return un(U::Cmp(kind), bin(B::Sub, idx(n.clone()), idx(bound)));
    }
    un(U::Cmp(kind), bin(B::Sub, x, y))
}
fn select(c: X, x: X, y: X) -> X {
    if x == y {
        return x;
    }
    if let Some(k) = c.number() {
        return if k == 0.0 { y } else { x };
    }
    if let Node::Unary(U::Cmp(0), v) = &*c
        && !matches!(&**v, Node::Binary(B::Sub, ..))
    {
        return select(v.clone(), y, x);
    }
    // Intersections of zero masks commute. Keep load predicates inside
    // comparisons, and complements (a zero true branch) outermost.
    if y.number() == Some(0.0)
        && let Node::Select(inner, a, b) = &*x
    {
        if a.number() == Some(0.0) {
            return select(inner.clone(), a.clone(), select(c, b.clone(), y));
        }
        if b.number() == Some(0.0)
            && matches!(&*c, Node::Idx(_))
            && matches!(&**inner, Node::Unary(U::Cmp(_), _))
        {
            return select(inner.clone(), select(c, a.clone(), b.clone()), y);
        }
    }
    Rc::new(Node::Select(c, x, y))
}
fn cast(spec: &OpSpec, tag: u32, x: X) -> X {
    match &*x {
        Node::Unary(U::Cast(k), _) if *k == tag => x,
        Node::Idx(i) if i.constant() == Some(0) => x,
        Node::Idx(_)
            if matches!(
                (tag, x.load_dtype(spec)),
                (16, Some(SpecDType::Bf16))
                    | (17, Some(SpecDType::F16))
                    | (32, Some(SpecDType::F32))
                    | (8, Some(SpecDType::E4m3))
            ) =>
        {
            x
        }
        Node::Select(c, a, b) => select(
            c.clone(),
            cast(spec, tag, a.clone()),
            cast(spec, tag, b.clone()),
        ),
        _ => un(U::Cast(tag), x),
    }
}
impl Node {
    fn under(self: &X, guard: &X, inverted: bool) -> X {
        let visit = |x: &X| x.under(guard, inverted);
        match &**self {
            Self::Select(c, x, y) if c == guard => visit(if inverted { y } else { x }),
            Self::Select(c, x, y) => select(c.clone(), visit(x), visit(y)),
            Self::Binary(op, x, y) => bin(*op, visit(x), visit(y)),
            Self::Unary(op, x) => un(*op, visit(x)),
            Self::Reduce(op, id, n, x) => Rc::new(Self::Reduce(*op, *id, *n, visit(x))),
            _ => self.clone(),
        }
    }
    fn has_reduction(&self) -> bool {
        match self {
            Self::Reduce(..) => true,
            Self::Unary(_, x) => x.has_reduction(),
            Self::Binary(_, x, y) => x.has_reduction() || y.has_reduction(),
            Self::Select(c, x, y) => c.has_reduction() || x.has_reduction() || y.has_reduction(),
            _ => false,
        }
    }
    fn integral(&self, spec: &OpSpec) -> bool {
        match self {
            Self::Unary(U::Cmp(_), _) => true,
            Self::Binary(B::Add | B::Mul | B::Sub, x, y) => x.integral(spec) && y.integral(spec),
            Self::Idx(i) => {
                i.constant().is_some()
                    || self
                        .load_dtype(spec)
                        .is_some_and(|t| !t.is_float_or_quant())
            }
            Self::Literal(k) => k.fract() == 0.0,
            _ => false,
        }
    }
    fn load_id(&self) -> Option<u32> {
        let Self::Idx(i) = self else { return None };
        let Term::Load(id, _) = i.single()? else {
            return None;
        };
        Some(*id)
    }
    fn load_dtype(&self, spec: &OpSpec) -> Option<SpecDType> {
        let ParamSpec::Buffer { dtype, .. } = spec.params.get(self.load_id()? as usize)? else {
            return None;
        };
        Some(*dtype)
    }
    fn index(&self) -> Result<&Index, String> {
        if let Self::Idx(i) = self {
            Ok(i)
        } else {
            Err("non-affine integer operand".into())
        }
    }
    fn number(&self) -> Option<f64> {
        match self {
            Self::Literal(f) => Some(*f),
            Self::Idx(i) => i.constant().map(|n| n as f64),
            _ => None,
        }
    }
    fn bind(&self, id: u32, value: &Index) -> Result<X, String> {
        let subst = |x: &X| x.bind(id, value);
        Ok(match self {
            Self::Idx(i) => idx(i.bind(id, value)?),
            Self::Literal(f) => lit(*f),
            Self::Unary(op, x) => un(*op, subst(x)?),
            Self::Binary(op, x, y) => bin(*op, subst(x)?, subst(y)?),
            Self::Select(c, x, y) => {
                let c = subst(c)?;
                select(
                    c.clone(),
                    subst(x)?.under(&c, false),
                    subst(y)?.under(&c, true),
                )
            }
            Self::Reduce(op, v, n, x) => Rc::new(Self::Reduce(*op, *v, *n, subst(x)?)),
            _ => return Err("unresolved bit-level operation in collective".into()),
        })
    }
    fn math(&self, guards: &mut Vec<X>, budget: &mut usize) -> Result<E, String> {
        *budget = budget
            .checked_sub(1)
            .ok_or("scalar projection expansion limit")?;
        Ok(match self {
            Self::Idx(i) => i.math()?,
            Self::Literal(f) => {
                let d = verikernel_spec_io::f64_to_dy_exact(*f).ok_or("nonfinite scalar")?;
                let (num, den) = match d.e {
                    -127..=-1 => (d.m, 1u128 << -d.e),
                    0..=126 => (
                        d.m.checked_mul(1i128 << d.e)
                            .ok_or("scalar numerator overflow")?,
                        1,
                    ),
                    _ => return Err("literal outside CoreRat range".into()),
                };
                E::Const(CoreRat { num, den })
            }
            Self::Unary(op, x) => unary(*op, x.math(guards, budget)?),
            Self::Binary(op, x, y) => binary(*op, x.math(guards, budget)?, y.math(guards, budget)?),
            Self::Select(c, x, y) => {
                let id = guards.iter().position(|g| g == c).unwrap_or_else(|| {
                    guards.push(c.clone());
                    guards.len() - 1
                });
                E::Ite(
                    id as u32,
                    Box::new(x.math(guards, budget)?),
                    Box::new(y.math(guards, budget)?),
                )
            }
            Self::Reduce(op, id, n, x) => {
                let body = Box::new(x.math(guards, budget)?);
                match op {
                    B::Add => E::ReduceSum {
                        var_id: *id,
                        lo: 0,
                        hi: *n,
                        body,
                    },
                    B::Max => E::ReduceMax {
                        var_id: *id,
                        lo: 0,
                        hi: *n,
                        body,
                    },
                    B::Min => E::ReduceMin {
                        var_id: *id,
                        lo: 0,
                        hi: *n,
                        body,
                    },
                    _ => return Err("unsupported reduction operator".into()),
                }
            }
            _ => return Err("unrecognized bit-level transcendental idiom".into()),
        })
    }
}

fn binary32_literal(site_id: u32, value: f64) -> Result<FuncEquivCert, String> {
    let projected = f64::from(value as f32);
    let dy = |v| verikernel_spec_io::f64_to_dy_exact(v).ok_or("nonfinite binary32 projection");
    let lhs = lit(projected).math(&mut vec![], &mut 1)?;
    let rhs = lit(value).math(&mut vec![], &mut 1)?;
    let witness = FuncProof::ConstApproxEq {
        actual_dy: dy(projected)?,
        expected_dy: dy(value)?,
        max_rel_ulps: 1,
    };
    Ok(FuncEquivCert {
        site_id,
        lhs,
        rhs,
        witness,
    })
}
