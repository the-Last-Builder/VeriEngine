//! Row-major byte and element offsets. Keep quotient and indirect-load terms structural:
//! two unrelated gathers must not acquire the same atom because their ranges happen to agree.
use super::*;
use verikernel_spec_io::ShapeDimExpr;

pub(super) const LANE: u32 = 3;
pub(super) const WARP: u32 = 4;
pub(super) const PARAM: u32 = 16;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Term {
    Var(u32, i64),
    Load(u32, Index),
    Quot(Index, i64),
    Product(Index, Index),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Index {
    terms: BTreeMap<Term, i64>,
    offset: i64,
}

impl Index {
    pub fn num(offset: i64) -> Self {
        Self {
            offset,
            ..Self::default()
        }
    }

    pub fn var(id: u32, size: i64) -> Self {
        if size == 1 {
            Self::default()
        } else {
            Self::term(Term::Var(id, size))
        }
    }

    fn term(t: Term) -> Self {
        Self {
            terms: BTreeMap::from([(t, 1)]),
            offset: 0,
        }
    }

    pub fn load(id: u32, index: Index) -> Self {
        Self::term(Term::Load(id, index))
    }

    pub fn single(&self) -> Option<&Term> {
        if self.offset == 0 && self.terms.len() == 1 {
            self.terms
                .first_key_value()
                .and_then(|(t, &k)| (k == 1).then_some(t))
        } else {
            None
        }
    }

    pub fn offset(&self) -> i64 {
        self.offset
    }

    pub fn constant(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.offset)
    }

    pub fn fixed(&self) -> Result<i64, String> {
        self.constant()
            .ok_or_else(|| format!("dynamic extent {self:?}"))
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, String> {
        let mut out = self.clone();
        out.offset = out
            .offset
            .checked_add(rhs.offset)
            .ok_or("index offset overflow")?;
        for (t, k) in &rhs.terms {
            let v = out.terms.entry(t.clone()).or_default();
            *v = v.checked_add(*k).ok_or("index addition overflow")?;
            if *v == 0 {
                out.terms.remove(t);
            }
        }
        Ok(out)
    }

    pub fn plus(&self, n: i64) -> Result<Self, String> {
        self.add(&Self::num(n))
    }

    pub fn scale(&self, n: i64) -> Result<Self, String> {
        if n == 0 {
            return Ok(Self::default());
        }
        let mut out = self.clone();
        for k in out.terms.values_mut().chain([&mut out.offset]) {
            *k = k.checked_mul(n).ok_or("index scale overflow")?;
        }
        Ok(out)
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self, String> {
        if let Some(k) = self.constant() {
            return rhs.scale(k);
        }
        if let Some(k) = rhs.constant() {
            return self.scale(k);
        }
        let mut out = self
            .scale(rhs.offset)?
            .add(&rhs.scale(self.offset)?)?
            .plus(
                self.offset
                    .checked_mul(rhs.offset)
                    .and_then(i64::checked_neg)
                    .ok_or("product overflow")?,
            )?;
        for (x, k) in &self.terms {
            for (y, m) in &rhs.terms {
                let (a, b) = if x < y { (x, y) } else { (y, x) };
                let t = Term::Product(Self::term(a.clone()), Self::term(b.clone()));
                out =
                    out.add(&Self::term(t).scale(k.checked_mul(*m).ok_or("stride overflow")?)?)?;
            }
        }
        Ok(out)
    }

    pub fn bounds(&self) -> Option<(i64, i64)> {
        let (mut lo, mut hi) = (self.offset, self.offset);
        // Recover the bound of a remainder even if the quotient and dividend
        // are individually unbounded or their naive interval bounds overlap.
        let mut terms = self.terms.clone();
        for (t, &k) in &self.terms {
            if let Term::Quot(x, d) = t
                && let Some(n) = x.single()
                && let Some(&factor) = terms.get(n)
                && factor.checked_mul(-d) == Some(k)
                && terms.get(t) == Some(&k)
            {
                terms.remove(t);
                terms.remove(n);
                let span = factor.checked_mul(d - 1)?;
                lo = lo.checked_add(span.min(0))?;
                hi = hi.checked_add(span.max(0))?;
            }
        }
        // A quotient can itself be the dividend of a remainder. Nested
        // divisions have already been fused into one divisor by split().
        for (t, &k) in &self.terms {
            let Term::Quot(x, d) = t else { continue };
            if !terms.contains_key(t) {
                continue;
            }
            if let Some((other, span)) = terms.iter().find_map(|(s, f)| {
                let Term::Quot(y, b) = s else { return None };
                if x == y && d > b && d % b == 0 && f.checked_mul(-(d / b)) == Some(k) {
                    Some((s.clone(), f.checked_mul(d / b - 1)?))
                } else {
                    None
                }
            }) {
                terms.remove(&other);
                terms.remove(t);
                lo = lo.checked_add(span.min(0))?;
                hi = hi.checked_add(span.max(0))?;
            }
        }
        for (term, k) in &terms {
            let (a, b) = match term {
                Term::Var(_, n) if *n > 0 => (0, n - 1),
                Term::Quot(x, d) => {
                    let (a, b) = x.bounds()?;
                    (a.div_euclid(*d), b.div_euclid(*d))
                }
                _ => return None,
            };
            lo = lo.checked_add(k.checked_mul(if *k < 0 { b } else { a })?)?;
            hi = hi.checked_add(k.checked_mul(if *k < 0 { a } else { b })?)?;
        }
        Some((lo, hi))
    }

    /// Split exact multiples first. Only discard a residual if all of its possible
    /// values lie in a single Euclidean bucket.
    pub fn split(&self, d: i64) -> Result<(Self, Self), String> {
        if d <= 0 {
            return Err("nonpositive index divisor".into());
        }
        if let Some((a, b)) = self.bounds()
            && a.div_euclid(d) == b.div_euclid(d)
        {
            let k = a.div_euclid(d);
            return Ok((
                Self::num(k),
                self.plus(k.checked_mul(-d).ok_or("index quotient overflow")?)?,
            ));
        }
        let mut q = Self::num(self.offset.div_euclid(d));
        let mut r = Self::num(self.offset.rem_euclid(d));
        for (t, k) in &self.terms {
            if k / d != 0 {
                q.terms.insert(t.clone(), k / d);
            }
            if k % d != 0 {
                r.terms.insert(t.clone(), k % d);
            }
        }
        // Reconstruct row and column after combining terms of the form
        // (lane / width) * stride + (lane % width) * vector_width.
        for (t, &k) in &self.terms {
            if let Term::Quot(x, width) = t
                && let Some(v) = x.single()
                && let Some(&factor) = r.terms.get(v)
                && let Some(n) = factor.checked_mul(*width)
                && let Some(row) = k.checked_add(n)
                && row % d == 0
                && n != i64::MIN
                && n.abs() < d
            {
                if row == 0 {
                    q.terms.remove(t);
                } else {
                    q.terms.insert(t.clone(), row / d);
                }
                r.terms.insert(t.clone(), -n);
            }
        }
        for (t, &k) in &self.terms {
            if let Term::Quot(x, width) = t
                && let Some(adjust) = r.terms.iter().find_map(|(s, f)| {
                    if let Term::Quot(y, base) = s
                        && x == y
                        && width > base
                        && width % base == 0
                    {
                        let n = f.checked_mul(width / base)?;
                        if n.checked_abs()? < d && k.checked_add(n)? % d == 0 {
                            return Some(n);
                        }
                    }
                    None
                })
            {
                let row = (k + adjust) / d;
                if row == 0 {
                    q.terms.remove(t);
                } else {
                    q.terms.insert(t.clone(), row);
                }
                r.terms.insert(t.clone(), -adjust);
            }
        }
        if let Some((a, b)) = r.bounds()
            && a.div_euclid(d) == b.div_euclid(d)
        {
            q = q.plus(a.div_euclid(d))?;
        } else {
            // A bounded inner column cannot change the quotient of an aligned
            // outer row. Peel it before interning a residual symbolic quotient.
            let mut strides = r.terms.values().map(|v| v.abs()).collect::<Vec<_>>();
            strides.sort_unstable();
            for stride in strides.into_iter().rev() {
                if stride <= 1 || d % stride != 0 {
                    continue;
                }
                let mut inner = r.clone();
                inner.offset %= stride;
                inner.terms.retain(|_, v| *v % stride != 0);
                if inner
                    .bounds()
                    .is_some_and(|(lo, hi)| lo >= 0 && hi < stride)
                {
                    r = r.add(&inner.scale(-1)?)?;
                    break;
                }
            }
            let mut common = d;
            for v in r.terms.values() {
                let mut v = v.rem_euclid(common);
                while v != 0 {
                    (common, v) = (v, common % v);
                }
            }
            for k in r.terms.values_mut().chain([&mut r.offset]) {
                *k /= common;
            }
            let t = match r.single() {
                Some(Term::Quot(x, m)) => Self::term(Term::Quot(
                    x.clone(),
                    m.checked_mul(d / common).ok_or("quotient overflow")?,
                )),
                _ => Self::term(Term::Quot(r, d / common)),
            };
            q = q.add(&t)?;
        }
        Ok((q.clone(), self.add(&q.scale(-d)?)?))
    }

    pub fn unflatten(&self, shape: &[Self]) -> Result<Vec<Self>, String> {
        let mut coords = vec![Self::default(); shape.len()];
        let mut cur = self.clone();
        for i in (1..shape.len()).rev() {
            if let Some(d) = shape[i].constant() {
                (cur, coords[i]) = cur.split(d)?;
            } else {
                // For symbolic leading dimensions recover row * stride + column.
                // The active store must be in range; bounds/coverage are separate obligations.
                let mut row = Self::default();
                for (t, &k) in &cur.terms {
                    if let Term::Product(a, b) = t {
                        if *a == shape[i] {
                            row = row.add(&b.scale(k)?)?;
                        }
                        if *b == shape[i] && a != b {
                            row = row.add(&a.scale(k)?)?;
                        }
                    }
                }
                coords[i] = cur.add(&row.mul(&shape[i])?.scale(-1)?)?;
                cur = row;
            }
        }
        if let Some(first) = coords.first_mut() {
            *first = cur;
        }
        Ok(coords)
    }

    pub fn flatten(coords: &[Self], shape: &[Self]) -> Result<Self, String> {
        if coords.len() != shape.len() {
            return Err("tensor coordinate rank mismatch".into());
        }
        let mut out = Self::default();
        for (x, d) in coords.iter().zip(shape) {
            out = out.mul(d)?.add(x)?;
        }
        Ok(out)
    }

    pub fn bind(&self, id: u32, value: &Self) -> Result<Self, String> {
        let mut out = Self::num(self.offset);
        for (t, k) in &self.terms {
            let x = match t {
                Term::Var(v, _) if *v == id => value.clone(),
                Term::Var(..) => Self::term(t.clone()),
                Term::Load(i, a) => Self::load(*i, a.bind(id, value)?),
                Term::Quot(a, d) => a.bind(id, value)?.split(*d)?.0,
                Term::Product(a, b) => a.bind(id, value)?.mul(&b.bind(id, value)?)?,
            };
            out = out.add(&x.scale(*k)?)?;
        }
        Ok(out)
    }

    pub fn math(&self) -> Result<E, String> {
        let mut acc = None;
        for (t, &k) in &self.terms {
            let x = match t {
                Term::Var(id, _) => E::Atom(*id),
                Term::Load(id, x) => unary(U::Load(*id), x.math()?),
                Term::Quot(x, d) => unary(
                    U::OpaqueSigned(u32::try_from(*d).map_err(|_| "quotient tag overflow")?),
                    x.math()?,
                ),
                Term::Product(a, b) => binary(B::Mul, a.math()?, b.math()?),
            };
            let term = if k == 1 { x } else { binary(B::Mul, x, int(k)) };
            acc = Some(if let Some(a) = acc {
                binary(B::Add, a, term)
            } else {
                term
            });
        }
        Ok(match acc {
            Some(a) if self.offset != 0 => binary(B::Add, a, int(self.offset)),
            Some(a) => a,
            None => int(self.offset),
        })
    }
}

pub(super) fn dimension(spec: &OpSpec, s: &str) -> Result<Index, String> {
    fn lower(spec: &OpSpec, d: &ShapeDimExpr) -> Result<Index, String> {
        use ShapeDimExpr::*;
        let number = |x: u64| i64::try_from(x).map_err(|_| "shape dimension overflow".to_string());
        match d {
            Const(n) => Ok(Index::num(number(*n)?)),
            Sym(s) => {
                if let Some(k) = spec.dims.get(s).and_then(|b| b.eq) {
                    return Ok(Index::num(number(k)?));
                }
                let i = spec
                    .params
                    .iter()
                    .position(|p| matches!(p,ParamSpec::Scalar{binds_dim:Some(dim),..} if dim==s))
                    .ok_or_else(|| format!("unbound dimension `{s}`"))?;
                Ok(Index::var(PARAM + i as u32, 0))
            }
            Mul(a, b) => lower(spec, a)?.mul(&lower(spec, b)?),
            Add(xs) => xs
                .iter()
                .try_fold(Index::default(), |a, b| a.add(&lower(spec, b)?)),
            DivConst { sym, divisor } => {
                Ok(lower(spec, &Sym(sym.clone()))?.split(number(*divisor)?)?.0)
            }
            CeilDiv(x, d) => {
                let d = number(*d)?;
                Ok(lower(spec, x)?.plus(d - 1)?.split(d)?.0)
            }
        }
    }
    lower(spec, &ShapeDimExpr::parse(s)?)
}
