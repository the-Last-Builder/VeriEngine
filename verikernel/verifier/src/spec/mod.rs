//! Immutable compositional-DAG `OpSpec`, symbolic `ShapeDimExpr`, and optimizer-owned `LaunchBinding`.

pub mod eval;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::ir::{DType, TargetArch};

pub use eval::{
    ConcreteInputs, EvalError, EvalOutputWithMagnitude, eval_op_spec, eval_op_spec_encoded,
    eval_op_spec_with_magnitude,
};

/// Immutable mathematical and framing specification owned by the operator author.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpSpec {
    pub op_name: String,
    #[serde(default)]
    pub dims: BTreeMap<String, DimBound>,
    pub params: Vec<ParamSpec>,
    pub numerics: NumericsPolicy,
    /// Acyclic compositional DAG of pure tensor primitives defining the operator's mathematical semantics.
    pub math: Vec<TensorNode>,
}

/// Symbolic dimension precondition on a named dimension (`min`, `max`, `eq`, `multiple_of`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimBound {
    pub min: Option<u64>,
    pub max: Option<u64>,
    pub eq: Option<u64>,
    pub multiple_of: Option<u64>,
}

/// Symbolic arithmetic dimension expression used in `OpSpec` buffer shapes, node parameters,
/// and `LaunchBinding` grid dimensions.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShapeDimExpr {
    Const(u64),
    Sym(String),
    DivConst { sym: String, divisor: u64 },
    CeilDiv(Box<ShapeDimExpr>, u64),
    Mul(Box<ShapeDimExpr>, Box<ShapeDimExpr>),
    Add(Vec<ShapeDimExpr>),
}

impl fmt::Display for ShapeDimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(v) => write!(f, "{v}"),
            Self::Sym(s) => f.write_str(s),
            Self::DivConst { sym, divisor } => write!(f, "{sym} / {divisor}"),
            Self::CeilDiv(inner, divisor) => write!(f, "cdiv({inner}, {divisor})"),
            Self::Mul(lhs, rhs) => {
                let fmt_child = |e: &Self| match e {
                    Self::Add(_) => format!("({e})"),
                    _ => e.to_string(),
                };
                write!(f, "{} * {}", fmt_child(lhs), fmt_child(rhs))
            }
            Self::Add(terms) => {
                for (i, t) in terms.iter().enumerate() {
                    if i > 0 {
                        f.write_str(" + ")?;
                    }
                    write!(f, "{t}")?;
                }
                Ok(())
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DimToken {
    Int(u64),
    Ident(String),
    Plus,
    Star,
    Slash,
    LParen,
    RParen,
    Comma,
}

fn tokenize_dim_expr(input: &str) -> Result<Vec<DimToken>, String> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                tokens.push(DimToken::Plus);
                i += 1;
            }
            b'*' => {
                tokens.push(DimToken::Star);
                i += 1;
            }
            b'/' => {
                tokens.push(DimToken::Slash);
                i += 1;
            }
            b'(' => {
                tokens.push(DimToken::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(DimToken::RParen);
                i += 1;
            }
            b',' => {
                tokens.push(DimToken::Comma);
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let slice = &input[start..i];
                let val = slice
                    .parse::<u64>()
                    .map_err(|e| format!("invalid integer literal `{slice}`: {e}"))?;
                tokens.push(DimToken::Int(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(DimToken::Ident(input[start..i].to_string()));
            }
            other => {
                return Err(format!(
                    "unexpected character `{}` in dimension expression `{input}`",
                    other as char
                ));
            }
        }
    }
    Ok(tokens)
}

struct DimParser {
    tokens: Vec<DimToken>,
    pos: usize,
}

impl DimParser {
    fn peek(&self) -> Option<&DimToken> {
        self.tokens.get(self.pos)
    }

    fn peek_next(&self) -> Option<&DimToken> {
        self.tokens.get(self.pos + 1)
    }

    fn bump(&mut self) -> Option<DimToken> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn parse_expr(&mut self) -> Result<ShapeDimExpr, String> {
        let first = self.parse_term()?;
        if !matches!(self.peek(), Some(DimToken::Plus)) {
            return Ok(first);
        }
        let mut terms = vec![first];
        while matches!(self.peek(), Some(DimToken::Plus)) {
            self.bump();
            terms.push(self.parse_term()?);
        }
        Ok(ShapeDimExpr::Add(terms))
    }

    fn parse_term(&mut self) -> Result<ShapeDimExpr, String> {
        let mut acc = self.parse_factor()?;
        while matches!(self.peek(), Some(DimToken::Star)) {
            self.bump();
            let rhs = self.parse_factor()?;
            acc = ShapeDimExpr::Mul(Box::new(acc), Box::new(rhs));
        }
        Ok(acc)
    }

    fn parse_factor(&mut self) -> Result<ShapeDimExpr, String> {
        let lhs = self.parse_atom()?;
        if matches!(self.peek(), Some(DimToken::Slash)) {
            self.bump();
            let divisor = match self.bump() {
                Some(DimToken::Int(d)) if d > 0 => d,
                Some(DimToken::Int(0)) => {
                    return Err("exact division `/` divisor must be > 0, got 0".to_string());
                }
                _ => {
                    return Err(
                        "exact division `/` requires a positive integer constant divisor"
                            .to_string(),
                    );
                }
            };
            if matches!(self.peek(), Some(DimToken::Slash)) {
                return Err("chained exact division `/` is not supported".to_string());
            }
            return match lhs {
                ShapeDimExpr::Sym(sym) => Ok(ShapeDimExpr::DivConst { sym, divisor }),
                ShapeDimExpr::Const(v) => {
                    if v % divisor == 0 {
                        Ok(ShapeDimExpr::Const(v / divisor))
                    } else {
                        Err(format!(
                            "constant exact division `{v} / {divisor}` is not evenly divisible"
                        ))
                    }
                }
                other => Err(format!(
                    "exact division `/` requires a dimension symbol on the left-hand side, got `{other}`"
                )),
            };
        }
        Ok(lhs)
    }

    fn parse_atom(&mut self) -> Result<ShapeDimExpr, String> {
        match self.peek() {
            Some(DimToken::Int(_)) => {
                if let Some(DimToken::Int(v)) = self.bump() {
                    Ok(ShapeDimExpr::Const(v))
                } else {
                    Err("expected integer literal".to_string())
                }
            }
            Some(DimToken::Ident(name))
                if name == "cdiv" && matches!(self.peek_next(), Some(DimToken::LParen)) =>
            {
                self.bump(); // `cdiv`
                self.bump(); // `(`
                let inner = self.parse_expr()?;
                if !matches!(self.bump(), Some(DimToken::Comma)) {
                    return Err("expected `,` in `cdiv(expr, divisor)`".to_string());
                }
                let divisor = match self.bump() {
                    Some(DimToken::Int(d)) if d > 0 => d,
                    Some(DimToken::Int(0)) => {
                        return Err("`cdiv` divisor must be > 0, got 0".to_string());
                    }
                    _ => {
                        return Err("`cdiv` second argument must be a positive integer constant"
                            .to_string());
                    }
                };
                if !matches!(self.bump(), Some(DimToken::RParen)) {
                    return Err("expected `)` closing `cdiv(...)`".to_string());
                }
                Ok(ShapeDimExpr::CeilDiv(Box::new(inner), divisor))
            }
            Some(DimToken::Ident(_)) => {
                if let Some(DimToken::Ident(s)) = self.bump() {
                    Ok(ShapeDimExpr::Sym(s))
                } else {
                    Err("expected dimension identifier".to_string())
                }
            }
            Some(DimToken::LParen) => {
                self.bump();
                let inner = self.parse_expr()?;
                if !matches!(self.bump(), Some(DimToken::RParen)) {
                    return Err("expected closing `)` in dimension expression".to_string());
                }
                Ok(inner)
            }
            Some(other) => Err(format!(
                "unexpected token `{other:?}` in dimension expression"
            )),
            None => Err("unexpected end of dimension expression".to_string()),
        }
    }
}

impl ShapeDimExpr {
    /// Parses a symbolic dimension expression (`"32"`, `"K"`, `"K / 16"`, `"cdiv(M, 128)"`,
    /// `"cdiv(K + 15, 16)"`, `"2 * I"`, `"Q + 2 * KV"`, parenthesized groupings).
    pub fn parse(tok: &str) -> Result<Self, String> {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            return Err("dimension expression must not be empty".to_string());
        }
        let tokens = tokenize_dim_expr(trimmed)?;
        let mut parser = DimParser { tokens, pos: 0 };
        let expr = parser.parse_expr()?;
        if parser.pos != parser.tokens.len() {
            return Err(format!(
                "unexpected trailing tokens in dimension expression `{trimmed}`"
            ));
        }
        Ok(expr)
    }

    /// Validates that every referenced symbol exists in `dims`, every `DivConst` divisor divides
    /// `dims[sym].eq` or `dims[sym].multiple_of`, every `CeilDiv` divisor is positive, and the
    /// expression is not statically zero when `allow_zero == false`.
    pub fn validate(
        &self,
        dims: &BTreeMap<String, DimBound>,
        allow_zero: bool,
    ) -> Result<(), String> {
        match self {
            Self::Const(v) => {
                if !allow_zero && *v == 0 {
                    return Err("dimension expression must be > 0, got 0".to_string());
                }
                Ok(())
            }
            Self::Sym(s) => {
                let bound = dims
                    .get(s)
                    .ok_or_else(|| format!("undeclared dimension `{s}`"))?;
                if !allow_zero && bound.eq == Some(0) {
                    return Err(format!(
                        "dimension `{s}` has eq=0 where positive dim required"
                    ));
                }
                Ok(())
            }
            Self::DivConst { sym, divisor } => {
                if *divisor == 0 {
                    return Err(format!("exact division `{sym} / 0` has zero divisor"));
                }
                let bound = dims
                    .get(sym)
                    .ok_or_else(|| format!("undeclared dimension `{sym}`"))?;
                let divisible = bound.eq.is_some_and(|e| e % *divisor == 0)
                    || bound
                        .multiple_of
                        .is_some_and(|m| m > 0 && m % *divisor == 0);
                if !divisible {
                    return Err(format!(
                        "exact division `{sym} / {divisor}` requires `dims.{sym}.eq` or `dims.{sym}.multiple_of` to be divisible by {divisor}"
                    ));
                }
                if !allow_zero && bound.eq == Some(0) {
                    return Err(format!(
                        "exact division `{sym} / {divisor}` evaluates to 0 where positive dim required"
                    ));
                }
                Ok(())
            }
            Self::CeilDiv(inner, divisor) => {
                if *divisor == 0 {
                    return Err(format!("`cdiv({inner}, 0)` has zero divisor"));
                }
                inner.validate(dims, allow_zero)
            }
            Self::Mul(lhs, rhs) => {
                lhs.validate(dims, allow_zero)?;
                rhs.validate(dims, allow_zero)
            }
            Self::Add(terms) => {
                if terms.is_empty() {
                    return Err("empty addition in dimension expression".to_string());
                }
                for term in terms {
                    term.validate(dims, true)?;
                }
                if !allow_zero && self.simplify(dims) == Self::Const(0) {
                    return Err(
                        "dimension expression evaluates to 0 where positive dim required"
                            .to_string(),
                    );
                }
                Ok(())
            }
        }
    }

    /// Evaluates this symbolic expression against concrete dimension assignments.
    pub fn eval(&self, concrete: &BTreeMap<String, usize>) -> Result<usize, String> {
        match self {
            Self::Const(v) => {
                usize::try_from(*v).map_err(|_| format!("dimension constant {v} overflows usize"))
            }
            Self::Sym(s) => concrete
                .get(s)
                .copied()
                .ok_or_else(|| format!("unresolved symbolic dim `{s}`")),
            Self::DivConst { sym, divisor } => {
                if *divisor == 0 {
                    return Err(format!("exact division `{sym} / 0` has zero divisor"));
                }
                let val = concrete
                    .get(sym)
                    .copied()
                    .ok_or_else(|| format!("unresolved symbolic dim `{sym}`"))?;
                let div = usize::try_from(*divisor)
                    .map_err(|_| format!("divisor {divisor} overflows usize"))?;
                if val % div != 0 {
                    return Err(format!(
                        "concrete dim `{sym}`={val} is not evenly divisible by {div}"
                    ));
                }
                Ok(val / div)
            }
            Self::CeilDiv(inner, divisor) => {
                if *divisor == 0 {
                    return Err(format!("`cdiv({inner}, 0)` has zero divisor"));
                }
                let val = inner.eval(concrete)?;
                let div = usize::try_from(*divisor)
                    .map_err(|_| format!("divisor {divisor} overflows usize"))?;
                Ok(val.div_ceil(div))
            }
            Self::Mul(lhs, rhs) => {
                let a = lhs.eval(concrete)?;
                let b = rhs.eval(concrete)?;
                a.checked_mul(b)
                    .ok_or_else(|| format!("overflow evaluating `{self}` ({a} * {b})"))
            }
            Self::Add(terms) => {
                let mut acc = 0usize;
                for t in terms {
                    let v = t.eval(concrete)?;
                    acc = acc
                        .checked_add(v)
                        .ok_or_else(|| format!("overflow evaluating `{self}`"))?;
                }
                Ok(acc)
            }
        }
    }

    /// Collects all symbolic dimension names referenced by this expression.
    pub fn referenced_syms(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Const(_) => {}
            Self::Sym(s) => {
                out.insert(s.clone());
            }
            Self::DivConst { sym, .. } => {
                out.insert(sym.clone());
            }
            Self::CeilDiv(inner, _) => inner.referenced_syms(out),
            Self::Mul(lhs, rhs) => {
                lhs.referenced_syms(out);
                rhs.referenced_syms(out);
            }
            Self::Add(terms) => {
                for t in terms {
                    t.referenced_syms(out);
                }
            }
        }
    }

    /// Simplifies this expression using constant `eq` and `multiple_of` facts from `dims`.
    pub(crate) fn simplify(&self, dims: &BTreeMap<String, DimBound>) -> Self {
        let raw = self.simplify_structural(dims);
        if let Some(linear) = to_linear_form(&raw, dims)
            && let Some(rebuilt) = from_linear_form(&linear, dims)
        {
            return rebuilt;
        }
        raw
    }

    fn simplify_structural(&self, dims: &BTreeMap<String, DimBound>) -> Self {
        match self {
            Self::Const(v) => Self::Const(*v),
            Self::Sym(s) => {
                if let Some(eq) = dims.get(s).and_then(|b| b.eq) {
                    Self::Const(eq)
                } else {
                    Self::Sym(s.clone())
                }
            }
            Self::DivConst { sym, divisor } => {
                if *divisor == 1 {
                    return Self::Sym(sym.clone()).simplify_structural(dims);
                }
                if let Some(eq) = dims.get(sym).and_then(|b| b.eq)
                    && *divisor > 0
                    && eq % *divisor == 0
                {
                    return Self::Const(eq / *divisor);
                }
                Self::DivConst {
                    sym: sym.clone(),
                    divisor: *divisor,
                }
            }
            Self::CeilDiv(inner, divisor) => {
                let s_inner = inner.simplify_structural(dims);
                if *divisor == 1 {
                    return s_inner;
                }
                match &s_inner {
                    Self::Const(v) if *divisor > 0 => Self::Const(v.div_ceil(*divisor)),
                    Self::Sym(sym) if *divisor > 0 && sym_divisible_by(dims, sym, *divisor) => {
                        Self::DivConst {
                            sym: sym.clone(),
                            divisor: *divisor,
                        }
                        .simplify_structural(dims)
                    }
                    Self::DivConst { sym, divisor: d1 }
                        if *divisor > 0
                            && d1
                                .checked_mul(*divisor)
                                .is_some_and(|prod| sym_divisible_by(dims, sym, prod)) =>
                    {
                        Self::DivConst {
                            sym: sym.clone(),
                            divisor: d1 * *divisor,
                        }
                        .simplify_structural(dims)
                    }
                    Self::Mul(lhs, rhs) if *divisor > 0 => {
                        let (c_opt, other) = match (lhs.as_ref(), rhs.as_ref()) {
                            (Self::Const(c), o) | (o, Self::Const(c)) => (Some(*c), o),
                            _ => (None, s_inner.as_ref_or_self()),
                        };
                        if let Some(c) = c_opt
                            && c > 0
                            && *divisor % c == 0
                        {
                            let reduced = *divisor / c;
                            if reduced == 1 {
                                return other.clone();
                            }
                            if let Self::Sym(sym) = other
                                && sym_divisible_by(dims, sym, reduced)
                            {
                                return Self::DivConst {
                                    sym: sym.clone(),
                                    divisor: reduced,
                                }
                                .simplify_structural(dims);
                            }
                            return Self::CeilDiv(Box::new(other.clone()), reduced)
                                .simplify_structural(dims);
                        }
                        Self::CeilDiv(Box::new(s_inner), *divisor)
                    }
                    _ => Self::CeilDiv(Box::new(s_inner), *divisor),
                }
            }
            Self::Mul(lhs, rhs) => {
                let a = lhs.simplify_structural(dims);
                let b = rhs.simplify_structural(dims);
                simplify_mul(a, b, dims)
            }
            Self::Add(terms) => {
                let mut flat = Vec::new();
                for t in terms {
                    let st = t.simplify_structural(dims);
                    if let Self::Add(sub) = st {
                        flat.extend(sub);
                    } else {
                        flat.push(st);
                    }
                }
                let mut const_sum: u64 = 0;
                let mut non_const = Vec::new();
                for t in flat {
                    if let Self::Const(v) = t {
                        const_sum = const_sum.saturating_add(v);
                    } else {
                        non_const.push(t);
                    }
                }
                non_const.sort();
                if const_sum > 0 || non_const.is_empty() {
                    non_const.push(Self::Const(const_sum));
                }
                if non_const.len() == 1 {
                    non_const.into_iter().next().unwrap_or(Self::Const(0))
                } else {
                    Self::Add(non_const)
                }
            }
        }
    }

    fn as_ref_or_self(&self) -> &Self {
        self
    }

    /// Computes conservative `(min, max)` value bounds over `dims` (where `max == None` means
    /// unbounded above).
    pub(crate) fn value_bounds(&self, dims: &BTreeMap<String, DimBound>) -> (u128, Option<u128>) {
        match self {
            Self::Const(v) => (u128::from(*v), Some(u128::from(*v))),
            Self::Sym(s) => {
                if let Some(b) = dims.get(s) {
                    if let Some(eq) = b.eq {
                        return (u128::from(eq), Some(u128::from(eq)));
                    }
                    let lo = u128::from(b.min.unwrap_or(0));
                    let hi = b.max.map(u128::from);
                    (lo, hi)
                } else {
                    (0, None)
                }
            }
            Self::DivConst { sym, divisor } => {
                if *divisor == 0 {
                    return (0, None);
                }
                let (lo, hi) = Self::Sym(sym.clone()).value_bounds(dims);
                let d = u128::from(*divisor);
                (lo / d, hi.map(|h| h / d))
            }
            Self::CeilDiv(inner, divisor) => {
                if *divisor == 0 {
                    return (0, None);
                }
                let (lo, hi) = inner.value_bounds(dims);
                let d = u128::from(*divisor);
                (lo.div_ceil(d), hi.map(|h| h.div_ceil(d)))
            }
            Self::Mul(lhs, rhs) => {
                let (l_lo, l_hi) = lhs.value_bounds(dims);
                let (r_lo, r_hi) = rhs.value_bounds(dims);
                let lo = l_lo.saturating_mul(r_lo);
                let hi = match (l_hi, r_hi) {
                    (Some(a), Some(b)) => a.checked_mul(b),
                    (Some(0), None) | (None, Some(0)) => Some(0),
                    _ => None,
                };
                (lo, hi)
            }
            Self::Add(terms) => {
                let mut lo: u128 = 0;
                let mut hi: Option<u128> = Some(0);
                for t in terms {
                    let (t_lo, t_hi) = t.value_bounds(dims);
                    lo = lo.saturating_add(t_lo);
                    hi = match (hi, t_hi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                (lo, hi)
            }
        }
    }
}

fn sym_divisible_by(dims: &BTreeMap<String, DimBound>, sym: &str, divisor: u64) -> bool {
    if divisor == 0 {
        return false;
    }
    dims.get(sym).is_some_and(|b| {
        b.eq.is_some_and(|e| e % divisor == 0)
            || b.multiple_of.is_some_and(|m| m > 0 && m % divisor == 0)
    })
}

fn simplify_mul(
    a: ShapeDimExpr,
    b: ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
) -> ShapeDimExpr {
    match (a, b) {
        (ShapeDimExpr::Const(0), _) | (_, ShapeDimExpr::Const(0)) => ShapeDimExpr::Const(0),
        (ShapeDimExpr::Const(1), other) | (other, ShapeDimExpr::Const(1)) => other,
        (ShapeDimExpr::Const(x), ShapeDimExpr::Const(y)) => match x.checked_mul(y) {
            Some(p) => ShapeDimExpr::Const(p),
            None => ShapeDimExpr::Mul(
                Box::new(ShapeDimExpr::Const(x)),
                Box::new(ShapeDimExpr::Const(y)),
            ),
        },
        (ShapeDimExpr::Const(c), ShapeDimExpr::DivConst { sym, divisor })
        | (ShapeDimExpr::DivConst { sym, divisor }, ShapeDimExpr::Const(c)) => {
            let g = gcd_u64(c, divisor);
            let num = c / g;
            let den = divisor / g;
            let base = if den == 1 {
                ShapeDimExpr::Sym(sym).simplify_structural(dims)
            } else {
                ShapeDimExpr::DivConst { sym, divisor: den }.simplify_structural(dims)
            };
            if num == 1 {
                base
            } else {
                ShapeDimExpr::Mul(Box::new(ShapeDimExpr::Const(num)), Box::new(base))
            }
        }
        (ShapeDimExpr::Const(c), ShapeDimExpr::Mul(inner_l, inner_r))
        | (ShapeDimExpr::Mul(inner_l, inner_r), ShapeDimExpr::Const(c)) => {
            if let ShapeDimExpr::Const(c2) = *inner_l
                && let Some(prod) = c.checked_mul(c2)
            {
                return simplify_mul(ShapeDimExpr::Const(prod), *inner_r, dims);
            }
            if let ShapeDimExpr::Const(c2) = *inner_r
                && let Some(prod) = c.checked_mul(c2)
            {
                return simplify_mul(ShapeDimExpr::Const(prod), *inner_l, dims);
            }
            ShapeDimExpr::Mul(
                Box::new(ShapeDimExpr::Const(c)),
                Box::new(ShapeDimExpr::Mul(inner_l, inner_r)),
            )
        }
        (other, ShapeDimExpr::Const(c)) => {
            ShapeDimExpr::Mul(Box::new(ShapeDimExpr::Const(c)), Box::new(other))
        }
        (lhs, rhs) => {
            if lhs <= rhs {
                ShapeDimExpr::Mul(Box::new(lhs), Box::new(rhs))
            } else {
                ShapeDimExpr::Mul(Box::new(rhs), Box::new(lhs))
            }
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum LinearAtom {
    One,
    Expr(ShapeDimExpr),
}

type Rational = (i128, u128); // (numerator, positive denominator), reduced

fn rat_reduce(num: i128, den: u128) -> Option<Rational> {
    if den == 0 {
        return None;
    }
    if num == 0 {
        return Some((0, 1));
    }
    let g = gcd_u128(num.unsigned_abs(), den);
    let g_i = i128::try_from(g).ok()?;
    Some((num / g_i, den / g))
}

fn rat_add(a: Rational, b: Rational) -> Option<Rational> {
    let g = gcd_u128(a.1, b.1);
    let den = (a.1 / g).checked_mul(b.1)?;
    let lhs = a.0.checked_mul(i128::try_from(b.1 / g).ok()?)?;
    let rhs = b.0.checked_mul(i128::try_from(a.1 / g).ok()?)?;
    rat_reduce(lhs.checked_add(rhs)?, den)
}

fn rat_mul_u64(a: Rational, k: u64) -> Option<Rational> {
    let num = a.0.checked_mul(i128::from(k))?;
    rat_reduce(num, a.1)
}

fn add_linear_term(
    map: &mut BTreeMap<LinearAtom, Rational>,
    atom: LinearAtom,
    coeff: Rational,
) -> Option<()> {
    if coeff.0 == 0 {
        return Some(());
    }
    let updated = match map.get(&atom).copied() {
        Some(prev) => rat_add(prev, coeff)?,
        None => coeff,
    };
    if updated.0 == 0 {
        map.remove(&atom);
    } else {
        map.insert(atom, updated);
    }
    Some(())
}

fn to_linear_form(
    expr: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
) -> Option<BTreeMap<LinearAtom, Rational>> {
    let mut map = BTreeMap::new();
    collect_linear(expr, (1, 1), dims, &mut map)?;
    Some(map)
}

fn collect_linear(
    expr: &ShapeDimExpr,
    scale: Rational,
    dims: &BTreeMap<String, DimBound>,
    out: &mut BTreeMap<LinearAtom, Rational>,
) -> Option<()> {
    match expr {
        ShapeDimExpr::Const(v) => {
            let coeff = rat_mul_u64(scale, *v)?;
            add_linear_term(out, LinearAtom::One, coeff)
        }
        ShapeDimExpr::Sym(s) => {
            if let Some(eq) = dims.get(s).and_then(|b| b.eq) {
                let coeff = rat_mul_u64(scale, eq)?;
                add_linear_term(out, LinearAtom::One, coeff)
            } else {
                add_linear_term(out, LinearAtom::Expr(ShapeDimExpr::Sym(s.clone())), scale)
            }
        }
        ShapeDimExpr::DivConst { sym, divisor } => {
            if *divisor == 0 {
                return None;
            }
            if let Some(eq) = dims.get(sym).and_then(|b| b.eq)
                && eq % *divisor == 0
            {
                let coeff = rat_mul_u64(scale, eq / *divisor)?;
                return add_linear_term(out, LinearAtom::One, coeff);
            }
            let den = scale.1.checked_mul(u128::from(*divisor))?;
            let coeff = rat_reduce(scale.0, den)?;
            add_linear_term(out, LinearAtom::Expr(ShapeDimExpr::Sym(sym.clone())), coeff)
        }
        ShapeDimExpr::Add(terms) => {
            for t in terms {
                collect_linear(t, scale, dims, out)?;
            }
            Some(())
        }
        ShapeDimExpr::Mul(lhs, rhs) => match (lhs.as_ref(), rhs.as_ref()) {
            (ShapeDimExpr::Const(c), inner) | (inner, ShapeDimExpr::Const(c)) => {
                let next_scale = rat_mul_u64(scale, *c)?;
                collect_linear(inner, next_scale, dims, out)
            }
            _ => add_linear_term(out, LinearAtom::Expr(expr.simplify_structural(dims)), scale),
        },
        ShapeDimExpr::CeilDiv(_, _) => {
            add_linear_term(out, LinearAtom::Expr(expr.simplify_structural(dims)), scale)
        }
    }
}

fn from_linear_form(
    map: &BTreeMap<LinearAtom, Rational>,
    dims: &BTreeMap<String, DimBound>,
) -> Option<ShapeDimExpr> {
    if map.is_empty() {
        return Some(ShapeDimExpr::Const(0));
    }
    let mut terms = Vec::with_capacity(map.len());
    for (atom, &(num, den)) in map {
        if num <= 0 {
            return None;
        }
        let num_u64 = u64::try_from(num).ok()?;
        let den_u64 = u64::try_from(den).ok()?;
        match atom {
            LinearAtom::One => {
                if den_u64 != 1 {
                    return None;
                }
                terms.push(ShapeDimExpr::Const(num_u64));
            }
            LinearAtom::Expr(e) => {
                let base = if den_u64 == 1 {
                    e.clone()
                } else if let ShapeDimExpr::Sym(sym) = e
                    && sym_divisible_by(dims, sym, den_u64)
                {
                    ShapeDimExpr::DivConst {
                        sym: sym.clone(),
                        divisor: den_u64,
                    }
                } else {
                    return None;
                };
                if num_u64 == 1 {
                    terms.push(base);
                } else {
                    terms.push(ShapeDimExpr::Mul(
                        Box::new(ShapeDimExpr::Const(num_u64)),
                        Box::new(base),
                    ));
                }
            }
        }
    }
    if terms.len() == 1 {
        terms.into_iter().next()
    } else {
        Some(ShapeDimExpr::Add(terms))
    }
}

/// Attempts exact symbolic subtraction `end - start` under `dims` (supporting `Slice` lengths such
/// as `D - D / 2 == D / 2`, `(Q + 2 * KV) - (Q + KV) == KV`, and `Const(e) - Const(s)`).
fn symbolic_sub(
    end: &ShapeDimExpr,
    start: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
) -> Result<Option<ShapeDimExpr>, String> {
    let e = end.simplify(dims);
    let s = start.simplify(dims);
    if s == ShapeDimExpr::Const(0) {
        return Ok(Some(e));
    }
    if let (ShapeDimExpr::Const(ev), ShapeDimExpr::Const(sv)) = (&e, &s) {
        if ev <= sv {
            return Err(format!("slice end ({ev}) must be > start ({sv})"));
        }
        return Ok(Some(ShapeDimExpr::Const(ev - sv)));
    }
    if let (Some(mut le), Some(ls)) = (to_linear_form(&e, dims), to_linear_form(&s, dims)) {
        for (atom, (num, den)) in ls {
            let neg = (-num, den);
            if add_linear_term(&mut le, atom, neg).is_none() {
                return Ok(None);
            }
        }
        if le.is_empty() {
            return Err(format!("slice `{end}` - `{start}` has zero length"));
        }
        if le.values().all(|&(num, _)| num <= 0) {
            return Err(format!("slice end `{end}` is not > start `{start}`"));
        }
        if let Some(diff) = from_linear_form(&le, dims) {
            return Ok(Some(diff));
        }
    }
    // Check conservative interval refutation when non-linear difference cannot be simplified.
    let (_, e_hi) = e.value_bounds(dims);
    let (s_lo, _) = s.value_bounds(dims);
    if let Some(eh) = e_hi
        && eh <= s_lo
    {
        return Err(format!("slice end `{end}` cannot exceed start `{start}`"));
    }
    Ok(None)
}

pub fn dim_exprs_equivalent(
    a: &ShapeDimExpr,
    b: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
) -> bool {
    a.simplify(dims) == b.simplify(dims)
}

fn collect_mul_factors(
    expr: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
    const_acc: &mut u128,
    sym_factors: &mut BTreeMap<ShapeDimExpr, usize>,
) {
    let s = expr.simplify(dims);
    match s {
        ShapeDimExpr::Const(v) => {
            *const_acc = const_acc.saturating_mul(u128::from(v));
        }
        ShapeDimExpr::Mul(lhs, rhs) => {
            collect_mul_factors(&lhs, dims, const_acc, sym_factors);
            collect_mul_factors(&rhs, dims, const_acc, sym_factors);
        }
        other => {
            *sym_factors.entry(other).or_insert(0) += 1;
        }
    }
}

fn shape_products_compatible(
    lhs: &[ShapeDimExpr],
    rhs: &[ShapeDimExpr],
    dims: &BTreeMap<String, DimBound>,
) -> bool {
    let mut c_l: u128 = 1;
    let mut f_l: BTreeMap<ShapeDimExpr, usize> = BTreeMap::new();
    for d in lhs {
        collect_mul_factors(d, dims, &mut c_l, &mut f_l);
    }
    let mut c_r: u128 = 1;
    let mut f_r: BTreeMap<ShapeDimExpr, usize> = BTreeMap::new();
    for d in rhs {
        collect_mul_factors(d, dims, &mut c_r, &mut f_r);
    }
    // If both products have the exact same symbolic multiset, their constant multipliers must match.
    if f_l == f_r {
        return c_l == c_r;
    }
    // Otherwise refute only if conservative value-bound intervals are provably disjoint.
    let prod_bounds = |shape: &[ShapeDimExpr]| -> (u128, Option<u128>) {
        let mut lo: u128 = 1;
        let mut hi: Option<u128> = Some(1);
        for d in shape {
            let (d_lo, d_hi) = d.value_bounds(dims);
            lo = lo.saturating_mul(d_lo);
            hi = match (hi, d_hi) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
        }
        (lo, hi)
    };
    let (l_lo, l_hi) = prod_bounds(lhs);
    let (r_lo, r_hi) = prod_bounds(rhs);
    if let Some(lh) = l_hi
        && lh < r_lo
    {
        return false;
    }
    if let Some(rh) = r_hi
        && rh < l_lo
    {
        return false;
    }
    true
}

/// Symbolically inferred tensor shape carried across `OpSpec::validate`.
///
/// Tracks `from_legacy_reduce_1d` so 1D results produced by legacy `Reduce` (default `axis: None`,
/// `keepdims: false` on a 2D `[D0, D1]` tensor) broadcast along axis 0 (`[D0, 1]`) when paired
/// with 2D tensors and match `[D0, 1]` declared output buffers, while general N-D tensors follow
/// standard right-aligned NumPy broadcasting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferredShape {
    pub dims: Vec<ShapeDimExpr>,
    pub from_legacy_reduce_1d: bool,
}

pub fn broadcast_inferred_shapes(
    inputs: &[&InferredShape],
    dims: &BTreeMap<String, DimBound>,
) -> Result<InferredShape, String> {
    let max_rank = inputs.iter().map(|s| s.dims.len()).max().unwrap_or(0);
    if max_rank == 0 {
        return Err("cannot broadcast empty tensor shapes".to_string());
    }
    let aligned: Vec<Vec<ShapeDimExpr>> = inputs
        .iter()
        .map(|s| {
            if max_rank == 2 && s.dims.len() == 1 && s.from_legacy_reduce_1d {
                vec![s.dims[0].clone(), ShapeDimExpr::Const(1)]
            } else {
                let mut padded = vec![ShapeDimExpr::Const(1); max_rank - s.dims.len()];
                padded.extend(s.dims.iter().cloned());
                padded
            }
        })
        .collect();

    let mut out_dims = Vec::with_capacity(max_rank);
    for axis in 0..max_rank {
        let mut cur = ShapeDimExpr::Const(1);
        for shape in &aligned {
            let d = shape[axis].simplify(dims);
            if cur == ShapeDimExpr::Const(1) {
                cur = d;
            } else if d == ShapeDimExpr::Const(1) || dim_exprs_equivalent(&cur, &d, dims) {
                // Compatible.
            } else {
                return Err(format!(
                    "incompatible broadcast dimensions `{cur}` vs `{d}` on axis {axis}"
                ));
            }
        }
        out_dims.push(cur);
    }

    let from_legacy_reduce_1d = if inputs.len() == 1 {
        inputs[0].from_legacy_reduce_1d
    } else {
        max_rank == 1 && inputs.iter().any(|s| s.from_legacy_reduce_1d)
    };

    Ok(InferredShape {
        dims: out_dims,
        from_legacy_reduce_1d,
    })
}

pub fn normalize_axis(axis: isize, rank: usize) -> Result<usize, String> {
    if rank == 0 {
        return Err("cannot index axis on rank-0 tensor".to_string());
    }
    let r = isize::try_from(rank).map_err(|_| "tensor rank overflows isize".to_string())?;
    let norm = if axis < 0 { r + axis } else { axis };
    if norm < 0 || norm >= r {
        return Err(format!(
            "axis {axis} out of range for tensor of rank {rank}"
        ));
    }
    Ok(norm as usize)
}

/// Element storage data type in `OpSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDType {
    U8,
    U16,
    U32,
    I32,
    U64,
    F16,
    Bf16,
    F32,
    E4m3,
    E2m1x2,
    Ue4m3,
    Ue8m0,
}

impl SpecDType {
    pub fn elem_bytes(self) -> u32 {
        match self {
            Self::U8 | Self::E4m3 | Self::E2m1x2 | Self::Ue4m3 | Self::Ue8m0 => 1,
            Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 => 8,
        }
    }

    pub fn to_core_dtype(self) -> Option<DType> {
        match self {
            Self::F16 => Some(DType::F16),
            Self::Bf16 => Some(DType::BF16),
            Self::F32 => Some(DType::F32),
            Self::E4m3 => Some(DType::E4M3),
            Self::E2m1x2 => Some(DType::E2M1),
            Self::Ue4m3 => Some(DType::UE4M3),
            Self::Ue8m0 => Some(DType::UE8M0),
            _ => None,
        }
    }

    /// Returns `true` for floating-point and quantized storage dtypes (excluding integer types).
    pub fn is_float_or_quant(self) -> bool {
        matches!(
            self,
            Self::F16
                | Self::Bf16
                | Self::F32
                | Self::E4m3
                | Self::E2m1x2
                | Self::Ue4m3
                | Self::Ue8m0
        )
    }

    /// Exact finite upper limit representable by this storage dtype as `f64`.
    pub fn max_finite_f64(self) -> Option<f64> {
        match self {
            Self::F32 => Some(f64::from(f32::MAX)),
            Self::F16 => Some(65_504.0),
            Self::Bf16 => Some(f64::from(f32::from_bits(0x7f7f_0000))),
            Self::E4m3 | Self::Ue4m3 => Some(448.0),
            Self::E2m1x2 => Some(6.0),
            // `ue8m0` max finite encoding is 0xfe -> 2^(254 - 127) = 2^127.
            Self::Ue8m0 => Some(f64::from(f32::from_bits(0x7f00_0000))),
            Self::U8 => Some(f64::from(u8::MAX)),
            Self::U16 => Some(f64::from(u16::MAX)),
            Self::U32 => Some(f64::from(u32::MAX)),
            Self::I32 => Some(f64::from(i32::MAX)),
            Self::U64 => Some(u64::MAX as f64),
        }
    }

    /// Exact finite lower limit representable by this storage dtype as `f64`.
    pub fn min_finite_f64(self) -> Option<f64> {
        match self {
            Self::F32 => Some(-f64::from(f32::MAX)),
            Self::F16 => Some(-65_504.0),
            Self::Bf16 => Some(-f64::from(f32::from_bits(0x7f7f_0000))),
            Self::E4m3 => Some(-448.0),
            Self::E2m1x2 => Some(-6.0),
            Self::Ue4m3 | Self::U8 | Self::U16 | Self::U32 | Self::U64 => Some(0.0),
            // `ue8m0` min finite encoding is 0x00 -> 2^-127 (f32 subnormal 0x0040_0000).
            Self::Ue8m0 => Some(f64::from(f32::from_bits(0x0040_0000))),
            Self::I32 => Some(f64::from(i32::MIN)),
        }
    }
}

/// Closed finite element/scalar value precondition `[min, max]` (`min <= x <= max`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValueRange {
    pub min: f64,
    pub max: f64,
}

/// Reference magnitude multiplied by `rel_tol` in `|hw - exact| <= abs_tol + rel_tol * scale`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToleranceScale {
    /// Standard elementwise bound: `scale = |exact|`.
    #[default]
    Exact,
    /// Cancellation-safe magnitude bound: `scale` is the cancellation-free term magnitude.
    Magnitude,
}

impl ToleranceScale {
    fn is_default(&self) -> bool {
        matches!(self, Self::Exact)
    }
}

/// Quantitative floating-point output error contract (`|hw - exact| <= abs_tol + rel_tol * scale`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ErrorTolerance {
    #[serde(default)]
    pub abs_tol: f64,
    #[serde(default)]
    pub rel_tol: f64,
    #[serde(default, skip_serializing_if = "ToleranceScale::is_default")]
    pub scale: ToleranceScale,
}

/// Buffer access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferAccess {
    In,
    Out,
    InOut,
}

/// Element-level uniqueness precondition on an immutable `in` integer index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BufferElemInvariant {
    /// All elements are pairwise distinct (`i != j => buf[i] != buf[j]`).
    Unique,
    /// All elements not equal to `value` are pairwise distinct
    /// (`i != j && buf[i] != value && buf[j] != value => buf[i] != buf[j]`).
    UniqueExcept {
        #[serde(default)]
        value: i64,
    },
}

/// Operator parameter declaration (`buffer` or `scalar`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamSpec {
    Buffer {
        name: String,
        dtype: SpecDType,
        /// Symbolic shape expressions (e.g. `["tokens", "hidden"]`, `["M", "K / 2"]`).
        shape: Vec<String>,
        access: BufferAccess,
        /// When true, writes targeting `slot_id == 0` on the outermost dimension are forbidden.
        #[serde(default)]
        null_slot_protected: bool,
        /// Optional element uniqueness invariant on immutable `in` integer index buffers.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elem_invariant: Option<BufferElemInvariant>,
        /// Optional closed finite input element value precondition `[min, max]`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_range: Option<ValueRange>,
        /// Optional per-buffer floating-point output error tolerance overriding `numerics.tolerance`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tolerance: Option<ErrorTolerance>,
    },
    Scalar {
        name: String,
        dtype: SpecDType,
        #[serde(default)]
        binds_dim: Option<String>,
        #[serde(default)]
        positive: bool,
        /// Optional closed finite scalar value precondition `[min, max]`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_range: Option<ValueRange>,
    },
}

impl ParamSpec {
    pub fn name(&self) -> &str {
        match self {
            Self::Buffer { name, .. } | Self::Scalar { name, .. } => name,
        }
    }
}

/// Numerical equivalence and safety policy for an operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumericsPolicy {
    pub mode: NumericsMode,
    /// Minimum floating-point accumulator precision (`f16` or `f32`).
    pub min_acc_dtype: SpecDType,
    #[serde(default = "default_true")]
    pub require_finite: bool,
    /// Optional default floating-point output error tolerance for `out`/`in_out` float buffers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<ErrorTolerance>,
}

fn default_true() -> bool {
    true
}

fn default_last_axis() -> isize {
    -1
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn is_zero_isize(v: &isize) -> bool {
    *v == 0
}

fn is_default_scatter_mode(m: &ScatterMode) -> bool {
    *m == ScatterMode::Write
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericsMode {
    ExactBitwise,
    ExactAlgebraic,
}

/// Elementwise algebraic operator inside `TensorNode::Pointwise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointwiseOp {
    Add,
    Sub,
    Mul,
    Div,
    Rsqrt,
    Exp,
    Tanh,
    Silu,
    Max,
    Min,
    CastBf16,
    Softcap,
    Scale,
    Neg,
    Abs,
    Sqrt,
    Log,
    Sin,
    Cos,
    Sigmoid,
    Gelu,
    CastF16,
    CastF32,
    FloorDiv,
    Mod,
    Where,
    CmpEq,
    CmpLt,
    CmpLe,
}

/// Reduction kind inside `TensorNode::Reduce`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceKind {
    Sum,
    Max,
    MeanSq,
    Min,
    AbsMax,
}

/// Update mode for `TensorNode::Scatter`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScatterMode {
    #[default]
    Write,
    Add,
}

/// Named output port classification for multi-output `TensorNode`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputPort {
    Primary,
    Indices,
    Scales,
    TensorScale,
    Lse,
}

/// Block-scaled quantization format for `TensorNode::Dequant` and `TensorNode::Quantize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockQuantFormat {
    /// NVFP4 `e2m1` (2 elems/byte) with `ue4m3` scale per 16 elements + optional tensor scale.
    Nvfp4Ue4m3B16,
    /// MXFP8 `e4m3` (1 elem/byte) with `ue8m0` scale per 32 elements (`raw=0 -> 2^-127`).
    Mxfp8Ue8m0B32,
}

/// Compositional pure-tensor DAG primitives defining `OpSpec.math`.
/// Quantized matrix products compose `Dequant` -> `Contract` without duplicating dequantization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TensorNode {
    Pointwise {
        out: String,
        func: PointwiseOp,
        inputs: Vec<String>,
        #[serde(default)]
        const_f64: Option<f64>,
    },
    Reduce {
        out: String,
        input: String,
        kind: ReduceKind,
        #[serde(default)]
        eps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axis: Option<isize>,
        #[serde(default, skip_serializing_if = "is_false")]
        keepdims: bool,
    },
    /// N-D batched or grouped/indexed matrix contraction `out = lhs @ rhs` (or `lhs @ rhs^T` when
    /// `transpose_rhs == true`).
    Contract {
        out: String,
        lhs: String,
        rhs: String,
        #[serde(default)]
        transpose_rhs: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lhs_index: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rhs_index: Option<String>,
    },
    Dequant {
        out: String,
        codes: String,
        scales: String,
        format: BlockQuantFormat,
        #[serde(default)]
        tensor_scale: Option<String>,
    },
    /// Scaled dot-product attention supporting 2D, 3D GQA, 4D batched, paged KV, causal/SWA masks,
    /// softcap, additive bias, attention sinks, and optional log-sum-exp output.
    Attention {
        out: String,
        q: String,
        k: String,
        v: String,
        scale: f64,
        #[serde(default)]
        causal: bool,
        #[serde(default)]
        swa_window: Option<u32>,
        #[serde(default)]
        varlen_cu_seqlens: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_lse: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_table: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kv_lens: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_softcap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_bias: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sinks: Option<String>,
    },
    /// Stateful 1D causal convolution over per-slot rolling history (`null_slot_id` state untouched).
    CausalConv1d {
        out: String,
        state_inout: String,
        input: String,
        weight: String,
        slot_ids: String,
        positions: String,
        window: u32,
        scale: f64,
        #[serde(default)]
        null_slot_id: u32,
    },
    Gather {
        out: String,
        table: String,
        indices: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axis: Option<isize>,
        #[serde(default, skip_serializing_if = "is_zero_usize")]
        batch_dims: usize,
    },
    Reshape {
        out: String,
        input: String,
        shape: Vec<String>,
    },
    Transpose {
        out: String,
        input: String,
        perm: Vec<usize>,
    },
    Slice {
        out: String,
        input: String,
        #[serde(default, skip_serializing_if = "is_zero_isize")]
        axis: isize,
        start: String,
        end: String,
    },
    Concat {
        out: String,
        inputs: Vec<String>,
        #[serde(default, skip_serializing_if = "is_zero_isize")]
        axis: isize,
    },
    Scatter {
        out: String,
        base: String,
        indices: String,
        values: String,
        #[serde(default, skip_serializing_if = "is_zero_isize")]
        axis: isize,
        #[serde(default, skip_serializing_if = "is_zero_usize")]
        batch_dims: usize,
        #[serde(default, skip_serializing_if = "is_default_scatter_mode")]
        mode: ScatterMode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        null_index: Option<i64>,
    },
    TopK {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_values: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_indices: Option<String>,
        input: String,
        k: String,
        #[serde(default = "default_last_axis")]
        axis: isize,
        #[serde(default = "default_true")]
        largest: bool,
    },
    Quantize {
        out_codes: String,
        out_scales: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_tensor_scale: Option<String>,
        input: String,
        format: BlockQuantFormat,
    },
}

impl TensorNode {
    /// Returns every `(output_name, OutputPort)` produced by this node in deterministic order.
    pub fn output_ports(&self) -> Vec<(&str, OutputPort)> {
        match self {
            Self::Pointwise { out, .. }
            | Self::Reduce { out, .. }
            | Self::Contract { out, .. }
            | Self::Dequant { out, .. }
            | Self::CausalConv1d { out, .. }
            | Self::Gather { out, .. }
            | Self::Reshape { out, .. }
            | Self::Transpose { out, .. }
            | Self::Slice { out, .. }
            | Self::Concat { out, .. }
            | Self::Scatter { out, .. } => vec![(out.as_str(), OutputPort::Primary)],
            Self::Attention { out, out_lse, .. } => {
                let mut ports = vec![(out.as_str(), OutputPort::Primary)];
                if let Some(lse) = out_lse {
                    ports.push((lse.as_str(), OutputPort::Lse));
                }
                ports
            }
            Self::TopK {
                out_values,
                out_indices,
                ..
            } => {
                let mut ports = Vec::new();
                if let Some(vals) = out_values {
                    ports.push((vals.as_str(), OutputPort::Primary));
                }
                if let Some(idxs) = out_indices {
                    ports.push((idxs.as_str(), OutputPort::Indices));
                }
                ports
            }
            Self::Quantize {
                out_codes,
                out_scales,
                out_tensor_scale,
                ..
            } => {
                let mut ports = vec![
                    (out_codes.as_str(), OutputPort::Primary),
                    (out_scales.as_str(), OutputPort::Scales),
                ];
                if let Some(ts) = out_tensor_scale {
                    ports.push((ts.as_str(), OutputPort::TensorScale));
                }
                ports
            }
        }
    }

    /// Returns every output tensor name produced by this node.
    pub fn output_names(&self) -> Vec<&str> {
        self.output_ports()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }

    /// Returns every tensor name referenced as an input by this node (including `Scatter.base`).
    pub fn input_names(&self) -> Vec<&str> {
        match self {
            Self::Pointwise { inputs, .. } | Self::Concat { inputs, .. } => {
                inputs.iter().map(String::as_str).collect()
            }
            Self::Reduce { input, .. }
            | Self::Reshape { input, .. }
            | Self::Transpose { input, .. }
            | Self::Slice { input, .. }
            | Self::TopK { input, .. }
            | Self::Quantize { input, .. } => vec![input.as_str()],
            Self::Contract {
                lhs,
                rhs,
                lhs_index,
                rhs_index,
                ..
            } => {
                let mut v = vec![lhs.as_str(), rhs.as_str()];
                if let Some(li) = lhs_index {
                    v.push(li.as_str());
                }
                if let Some(ri) = rhs_index {
                    v.push(ri.as_str());
                }
                v
            }
            Self::Dequant {
                codes,
                scales,
                tensor_scale,
                ..
            } => {
                let mut v = vec![codes.as_str(), scales.as_str()];
                if let Some(ts) = tensor_scale {
                    v.push(ts.as_str());
                }
                v
            }
            Self::Attention {
                q,
                k,
                v,
                varlen_cu_seqlens,
                page_table,
                kv_lens,
                score_bias,
                sinks,
                ..
            } => {
                let mut ins = vec![q.as_str(), k.as_str(), v.as_str()];
                if let Some(cu) = varlen_cu_seqlens {
                    ins.push(cu.as_str());
                }
                if let Some(pt) = page_table {
                    ins.push(pt.as_str());
                }
                if let Some(kl) = kv_lens {
                    ins.push(kl.as_str());
                }
                if let Some(sb) = score_bias {
                    ins.push(sb.as_str());
                }
                if let Some(snk) = sinks {
                    ins.push(snk.as_str());
                }
                ins
            }
            Self::CausalConv1d {
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                ..
            } => vec![
                state_inout.as_str(),
                input.as_str(),
                weight.as_str(),
                slot_ids.as_str(),
                positions.as_str(),
            ],
            Self::Gather { table, indices, .. } => vec![table.as_str(), indices.as_str()],
            Self::Scatter {
                base,
                indices,
                values,
                ..
            } => vec![base.as_str(), indices.as_str(), values.as_str()],
        }
    }

    /// Returns every input tensor name that a PTX implementation is required to read from memory
    /// (omits `Scatter.base` when an in-place `Scatter` writes directly into `out == base`).
    pub fn read_input_names(&self) -> Vec<&str> {
        match self {
            Self::Scatter {
                out,
                base,
                indices,
                values,
                ..
            } => {
                let mut refs = vec![indices.as_str(), values.as_str()];
                if base != out {
                    refs.push(base.as_str());
                }
                refs
            }
            _ => self.input_names(),
        }
    }
}

/// TMA shared-memory swizzle mode declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapSwizzle {
    #[default]
    None,
    B32,
    B64,
    B128,
}

/// Validated constant tile geometry for a `TensorMapBinding` (single source of truth shared by
/// lowering, the CPU simulator, and the `makos` adapter).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TmaTileGeometry {
    pub rank: usize,
    pub elem_bytes: u32,
    pub box_dims: Vec<u32>,
    pub elem_strides: Vec<u32>,
    pub axis_counts: Vec<u32>,
    pub inner_bytes: u32,
    pub tile_bytes: u32,
    pub swizzle_align_bytes: u32,
}

impl TensorMapSwizzle {
    pub fn to_core_swizzle(self) -> verikernel_core::ir::SwizzleKind {
        match self {
            Self::None => verikernel_core::ir::SwizzleKind::Linear,
            Self::B32 => verikernel_core::ir::SwizzleKind::Xor32B,
            Self::B64 => verikernel_core::ir::SwizzleKind::Xor64B,
            Self::B128 => verikernel_core::ir::SwizzleKind::Xor128B,
        }
    }

    /// Required shared-memory base alignment in bytes (`16` for `None`, `32`/`64`/`128` for XOR swizzles).
    pub const fn align_bytes(self) -> u32 {
        match self {
            Self::None => 16,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }
}

/// TMA interleave mode declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapInterleave {
    #[default]
    None,
    B16,
    B32,
}

/// TMA out-of-bounds fill policy declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapOobFill {
    #[default]
    Zero,
    NanRequestZeroFma,
}

/// Host-encoded 128-byte `CUtensorMap` descriptor contract attached to a `LaunchBinding`.
///
/// Dimensions follow CUDA `cuTensorMapEncodeTiled` convention (innermost contiguous axis `0`
/// first, rank `1..=5`), expressed in the bound `OpSpec` buffer's `SpecDType` storage elements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapBinding {
    /// Name of the `OpSpec` `ParamSpec::Buffer` backed by this tensor map.
    pub buffer: String,
    /// Tile box dimensions (innermost axis `0` first, rank `1..=5`, each in `1..=256`).
    pub box_dims: Vec<u32>,
    /// Element traversal strides (innermost first; empty defaults to all `1`s).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elem_strides: Vec<u32>,
    #[serde(default)]
    pub swizzle: TensorMapSwizzle,
    #[serde(default)]
    pub interleave: TensorMapInterleave,
    #[serde(default)]
    pub oob_fill: TensorMapOobFill,
}

impl TensorMapBinding {
    /// Returns effective per-axis element strides (defaulting to all `1`s when omitted).
    pub fn effective_elem_strides(&self) -> Vec<u32> {
        if self.elem_strides.is_empty() {
            vec![1; self.box_dims.len()]
        } else {
            self.elem_strides.clone()
        }
    }

    /// Validates constant `cuTensorMapEncodeTiled` box/stride/swizzle geometry for a bound buffer
    /// of rank `rank` and element width `elem_bytes`, returning the derived `TmaTileGeometry`.
    pub fn validate_tile_geometry(
        &self,
        map_name: &str,
        rank: usize,
        elem_bytes: u32,
    ) -> Result<TmaTileGeometry, String> {
        if rank == 0 || rank > 5 {
            return Err(format!(
                "tensor map `{map_name}` rank ({rank}) must be in 1..=5"
            ));
        }
        if elem_bytes == 0 {
            return Err(format!("tensor map `{map_name}` has zero element width"));
        }
        if self.box_dims.len() != rank {
            return Err(format!(
                "tensor map `{map_name}` box_dims rank ({}) disagrees with buffer shape rank ({rank})",
                self.box_dims.len()
            ));
        }
        let elem_strides = self.effective_elem_strides();
        if elem_strides.len() != rank {
            return Err(format!(
                "tensor map `{map_name}` elem_strides rank ({}) disagrees with rank ({rank})",
                elem_strides.len()
            ));
        }
        let mut axis_counts = Vec::with_capacity(rank);
        let mut tile_elems: u64 = 1;
        for (axis, (&bd, &es)) in self.box_dims.iter().zip(elem_strides.iter()).enumerate() {
            if bd == 0 || bd > 256 {
                return Err(format!(
                    "tensor map `{map_name}` box_dims[{axis}]={bd} must be in 1..=256"
                ));
            }
            if es == 0 || es > 8 {
                return Err(format!(
                    "tensor map `{map_name}` elem_strides[{axis}]={es} must be in 1..=8"
                ));
            }
            let cnt_u64 = u64::from(bd).div_ceil(u64::from(es));
            let cnt = u32::try_from(cnt_u64).map_err(|_| {
                format!("tensor map `{map_name}` axis[{axis}] element count overflow")
            })?;
            axis_counts.push(cnt);
            tile_elems = tile_elems
                .checked_mul(cnt_u64)
                .ok_or_else(|| format!("tensor map `{map_name}` tile element count overflow"))?;
        }
        let inner_bytes_u64 = u64::from(self.box_dims[0])
            .checked_mul(u64::from(elem_bytes))
            .ok_or_else(|| format!("tensor map `{map_name}` inner byte width overflow"))?;
        let inner_bytes = u32::try_from(inner_bytes_u64)
            .map_err(|_| format!("tensor map `{map_name}` inner byte width exceeds u32"))?;
        if inner_bytes == 0 || inner_bytes % 16 != 0 {
            return Err(format!(
                "tensor map `{map_name}` innermost box byte width ({inner_bytes}) must be a positive multiple of 16"
            ));
        }
        let swizzle_align_bytes = self.swizzle.align_bytes();
        if self.swizzle != TensorMapSwizzle::None && inner_bytes > swizzle_align_bytes {
            return Err(format!(
                "tensor map `{map_name}` innermost box byte width ({inner_bytes}) exceeds swizzle period ({swizzle_align_bytes})"
            ));
        }
        let tile_bytes_u64 = tile_elems
            .checked_mul(u64::from(elem_bytes))
            .ok_or_else(|| format!("tensor map `{map_name}` tile byte volume overflow"))?;
        let tile_bytes = u32::try_from(tile_bytes_u64)
            .map_err(|_| format!("tensor map `{map_name}` tile byte volume exceeds u32"))?;
        Ok(TmaTileGeometry {
            rank,
            elem_bytes,
            box_dims: self.box_dims.clone(),
            elem_strides,
            axis_counts,
            inner_bytes,
            tile_bytes,
            swizzle_align_bytes,
        })
    }
}

/// Optimizer-owned launch and binding geometry (strictly separated from immutable `OpSpec`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchBinding {
    pub entry: String,
    pub target_sm: String,
    #[serde(default)]
    pub cuda_minor_version: u32,
    pub block: [u32; 3],
    pub grid: [String; 3],
    #[serde(default)]
    pub static_smem_bytes: u32,
    #[serde(default)]
    pub dynamic_smem_bytes: u32,
    #[serde(default = "default_smem_limit")]
    pub max_smem_limit: u32,
    #[serde(default = "default_cluster")]
    pub cluster_ctas: u32,
    #[serde(default)]
    pub non_portable_cluster_optin: bool,
    #[serde(default)]
    pub pdl: bool,
    #[serde(default)]
    pub pdl_dependent: Vec<String>,
    /// Positional mapping from PTX `.param` indices to `OpSpec.params` names, `"zero"`, or
    /// `tensor_maps` keys.
    #[serde(default)]
    pub arg_map: Vec<String>,
    /// Host-encoded 128-byte `CUtensorMap` descriptors bound to `.param .align 64 .b8 [128]`
    /// kernel arguments.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tensor_maps: BTreeMap<String, TensorMapBinding>,
}

fn default_smem_limit() -> u32 {
    49_152
}

fn default_cluster() -> u32 {
    1
}

impl LaunchBinding {
    pub fn parsed_target_arch(&self) -> Option<TargetArch> {
        match self.target_sm.as_str() {
            "sm_120" => Some(TargetArch::Sm120),
            "sm_120a" => Some(TargetArch::Sm120a),
            _ => None,
        }
    }

    pub fn block_threads(&self) -> u32 {
        self.block[0]
            .saturating_mul(self.block[1])
            .saturating_mul(self.block[2])
    }
}

/// Spec validation error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecError {
    pub message: String,
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec error: {}", self.message)
    }
}

fn check_dequant_tensor_scale(
    ts_shape: &InferredShape,
    out_dims: &[ShapeDimExpr],
    dims: &BTreeMap<String, DimBound>,
) -> Result<(), String> {
    if ts_shape.dims.len() == 1 {
        let d0 = ts_shape.dims[0].simplify(dims);
        if d0 == ShapeDimExpr::Const(1) || dim_exprs_equivalent(&d0, &out_dims[0], dims) {
            return Ok(());
        }
        return Err(format!(
            "Dequant 1D tensor_scale dimension `{d0}` must be `1` or match outer dim `{}`",
            out_dims[0]
        ));
    }
    if ts_shape.dims.len() > out_dims.len() {
        return Err(format!(
            "Dequant tensor_scale rank ({}) exceeds output rank ({})",
            ts_shape.dims.len(),
            out_dims.len()
        ));
    }
    let pad = out_dims.len() - ts_shape.dims.len();
    for (i, td) in ts_shape.dims.iter().enumerate() {
        let s_td = td.simplify(dims);
        let s_od = out_dims[pad + i].simplify(dims);
        if s_td != ShapeDimExpr::Const(1) && !dim_exprs_equivalent(&s_td, &s_od, dims) {
            return Err(format!(
                "Dequant tensor_scale dim `{s_td}` incompatible with output dim `{s_od}` on axis {}",
                pad + i
            ));
        }
    }
    Ok(())
}

fn shapes_equal(a: &[ShapeDimExpr], b: &[ShapeDimExpr], dims: &BTreeMap<String, DimBound>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| dim_exprs_equivalent(x, y, dims))
}

fn check_head_divisibility(
    hq: &ShapeDimExpr,
    hkv: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
) -> Result<(), String> {
    let sq = hq.simplify(dims);
    let skv = hkv.simplify(dims);
    if let (ShapeDimExpr::Const(q_v), ShapeDimExpr::Const(kv_v)) = (&sq, &skv)
        && (*kv_v == 0 || *q_v < *kv_v || *q_v % *kv_v != 0)
    {
        return Err(format!(
            "Attention H_q ({q_v}) must be a positive multiple of H_kv ({kv_v})"
        ));
    }
    Ok(())
}

fn check_declared_output_shape(
    out_name: &str,
    port: OutputPort,
    inferred: &InferredShape,
    declared_dims: &[ShapeDimExpr],
    declared_dtype: SpecDType,
    dims: &BTreeMap<String, DimBound>,
) -> Result<(), String> {
    // Convert logical E2m1x2 shape [..., K] to storage shape [..., cdiv(K, 2)] when checking
    // against a declared E2m1x2 buffer.
    let expected_dims: Vec<ShapeDimExpr> =
        if declared_dtype == SpecDType::E2m1x2 && !inferred.dims.is_empty() {
            let mut d = inferred.dims.clone();
            if let Some(last) = d.last_mut() {
                *last = ShapeDimExpr::CeilDiv(Box::new(last.clone()), 2).simplify(dims);
            }
            d
        } else {
            inferred.dims.iter().map(|d| d.simplify(dims)).collect()
        };

    if shapes_equal(&expected_dims, declared_dims, dims) {
        return Ok(());
    }
    // Legacy 2D -> 1D Reduce `[D0]` matches declared `[D0, 1]` output buffers.
    if inferred.from_legacy_reduce_1d
        && expected_dims.len() == 1
        && declared_dims.len() == 2
        && dim_exprs_equivalent(&expected_dims[0], &declared_dims[0], dims)
        && dim_exprs_equivalent(&declared_dims[1], &ShapeDimExpr::Const(1), dims)
    {
        return Ok(());
    }
    // Quantize per-row `out_tensor_scale` `[...batch, rows, 1]` also accepts declared `[...batch, rows]`.
    if port == OutputPort::TensorScale
        && expected_dims.len() >= 2
        && dim_exprs_equivalent(
            &expected_dims[expected_dims.len() - 1],
            &ShapeDimExpr::Const(1),
            dims,
        )
        && shapes_equal(
            &expected_dims[..expected_dims.len() - 1],
            declared_dims,
            dims,
        )
    {
        return Ok(());
    }
    Err(format!(
        "output `{out_name}` inferred shape [{}] disagrees with declared buffer shape [{}]",
        expected_dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        declared_dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn validate_value_range(owner: &str, dtype: SpecDType, range: ValueRange, errs: &mut Vec<String>) {
    if !range.min.is_finite() || !range.max.is_finite() {
        errs.push(format!(
            "{owner} value_range [{}, {}] must have finite bounds",
            range.min, range.max
        ));
        return;
    }
    if range.min > range.max {
        errs.push(format!(
            "{owner} value_range has min ({}) > max ({})",
            range.min, range.max
        ));
    }
    if let Some(dt_min) = dtype.min_finite_f64()
        && range.min < dt_min
    {
        errs.push(format!(
            "{owner} value_range min ({}) is below `{dtype:?}` minimum finite value ({dt_min})",
            range.min
        ));
    }
    if let Some(dt_max) = dtype.max_finite_f64()
        && range.max > dt_max
    {
        errs.push(format!(
            "{owner} value_range max ({}) exceeds `{dtype:?}` maximum finite value ({dt_max})",
            range.max
        ));
    }
}

fn validate_error_tolerance(
    owner: &str,
    tol: ErrorTolerance,
    mode: NumericsMode,
    errs: &mut Vec<String>,
) {
    if !tol.abs_tol.is_finite() || tol.abs_tol < 0.0 {
        errs.push(format!(
            "{owner} tolerance abs_tol ({}) must be finite and >= 0",
            tol.abs_tol
        ));
    }
    if !tol.rel_tol.is_finite() || tol.rel_tol < 0.0 {
        errs.push(format!(
            "{owner} tolerance rel_tol ({}) must be finite and >= 0",
            tol.rel_tol
        ));
    }
    if mode == NumericsMode::ExactBitwise
        && ((tol.abs_tol.is_finite() && tol.abs_tol > 0.0)
            || (tol.rel_tol.is_finite() && tol.rel_tol > 0.0))
    {
        errs.push(format!(
            "{owner} tolerance (abs_tol={}, rel_tol={}) must be zero under `exact_bitwise` numerics mode",
            tol.abs_tol, tol.rel_tol
        ));
    }
}

impl OpSpec {
    pub fn from_json_str(s: &str) -> Result<Self, SpecError> {
        let spec: Self = serde_json::from_str(s).map_err(|e| SpecError {
            message: e.to_string(),
        })?;
        spec.validate()?;
        Ok(spec)
    }

    /// Returns `true` iff any parameter declares an explicit `value_range`, `numerics.tolerance`
    /// is set, or any buffer parameter declares a per-buffer `tolerance`.
    pub fn has_explicit_numerics_bounds(&self) -> bool {
        if self.numerics.tolerance.is_some() {
            return true;
        }
        self.params.iter().any(|p| match p {
            ParamSpec::Buffer {
                value_range,
                tolerance,
                ..
            } => value_range.is_some() || tolerance.is_some(),
            ParamSpec::Scalar { value_range, .. } => value_range.is_some(),
        })
    }

    /// Resolves the effective floating-point error tolerance for an `out`/`in_out` float or
    /// quantized buffer (`param.tolerance.or(self.numerics.tolerance)`).
    pub fn effective_tolerance(&self, buf_name: &str) -> Option<ErrorTolerance> {
        self.params.iter().find_map(|p| match p {
            ParamSpec::Buffer {
                name,
                dtype,
                access: BufferAccess::Out | BufferAccess::InOut,
                tolerance,
                ..
            } if name == buf_name && dtype.is_float_or_quant() => {
                tolerance.or(self.numerics.tolerance)
            }
            _ => None,
        })
    }

    /// Returns the effective element-uniqueness precondition for an immutable `in` buffer,
    /// honoring explicit `ParamSpec::Buffer.elem_invariant` or single-step decode `CausalConv1d`
    /// default (`UniqueExcept { value: null_slot_id }`, enforced identically in `eval_op_spec` and
    /// PTX lowering).
    pub fn effective_elem_invariant(&self, param_name: &str) -> Option<BufferElemInvariant> {
        if let Some(inv) = self.params.iter().find_map(|p| match p {
            ParamSpec::Buffer {
                name,
                elem_invariant,
                ..
            } if name == param_name => *elem_invariant,
            _ => None,
        }) {
            return Some(inv);
        }
        self.math.iter().find_map(|node| match node {
            TensorNode::CausalConv1d {
                slot_ids,
                null_slot_id,
                ..
            } if slot_ids == param_name => Some(BufferElemInvariant::UniqueExcept {
                value: i64::from(*null_slot_id),
            }),
            _ => None,
        })
    }

    /// Collect-all-errors static validation of `OpSpec` (parameters, symbolic `ShapeDimExpr`
    /// bounds, numerics, DAG acyclicity, multi-output uniqueness, and symbolic N-D shapes).
    pub fn validate(&self) -> Result<(), SpecError> {
        self.infer_shapes().map(|_| ())
    }

    /// Validates `OpSpec` and returns the single-source symbolically inferred N-D shape map for
    /// every parameter, intermediate tensor, and output port in `self.math`.
    pub fn infer_shapes(&self) -> Result<BTreeMap<String, InferredShape>, SpecError> {
        let mut errs = Vec::new();
        if self.op_name.trim().is_empty() {
            errs.push("op_name must be non-empty".to_string());
        }
        if self.params.is_empty() {
            errs.push("params must be non-empty".to_string());
        }
        if !matches!(self.numerics.min_acc_dtype, SpecDType::F16 | SpecDType::F32) {
            errs.push(format!(
                "numerics.min_acc_dtype must be `f16` or `f32`, got `{:?}`",
                self.numerics.min_acc_dtype
            ));
        }
        if let Some(tol) = self.numerics.tolerance {
            validate_error_tolerance("numerics", tol, self.numerics.mode, &mut errs);
        }

        const MAX_DIM_BOUND: u64 = 1u64 << 48;
        for (dim, b) in &self.dims {
            for (label, val) in [
                ("min", b.min),
                ("max", b.max),
                ("eq", b.eq),
                ("multiple_of", b.multiple_of),
            ] {
                if let Some(v) = val
                    && v > MAX_DIM_BOUND
                {
                    errs.push(format!(
                        "dim `{dim}` {label} ({v}) exceeds maximum safe symbolic bound ({MAX_DIM_BOUND})"
                    ));
                }
            }
            if let Some(m) = b.multiple_of
                && m == 0
            {
                errs.push(format!("dim `{dim}` multiple_of cannot be 0"));
            }
            if let (Some(mn), Some(mx)) = (b.min, b.max)
                && mn > mx
            {
                errs.push(format!("dim `{dim}` has min ({mn}) > max ({mx})"));
            }
            if let Some(eq_v) = b.eq {
                if let Some(mn) = b.min
                    && eq_v < mn
                {
                    errs.push(format!("dim `{dim}` eq ({eq_v}) < min ({mn})"));
                }
                if let Some(mx) = b.max
                    && eq_v > mx
                {
                    errs.push(format!("dim `{dim}` eq ({eq_v}) > max ({mx})"));
                }
                if let Some(m) = b.multiple_of
                    && m > 0
                    && eq_v % m != 0
                {
                    errs.push(format!(
                        "dim `{dim}` eq ({eq_v}) is not divisible by multiple_of ({m})"
                    ));
                }
            } else if let (Some(mx), Some(m)) = (b.max, b.multiple_of)
                && m > 0
            {
                let lo = b.min.unwrap_or(0);
                let first_mult = lo.div_ceil(m).saturating_mul(m);
                if first_mult > mx {
                    errs.push(format!(
                        "dim `{dim}` has no multiple of {m} in [{lo}, {mx}]"
                    ));
                }
            }
        }

        let mut seen = BTreeSet::<&str>::new();
        let mut available_tensors = BTreeSet::<String>::new();
        let mut writable_outputs = BTreeSet::<String>::new();
        let mut inout_buffers = BTreeSet::<String>::new();
        let mut shapes = BTreeMap::<String, InferredShape>::new();
        let mut declared_buffers = BTreeMap::<String, (Vec<ShapeDimExpr>, SpecDType)>::new();

        for p in &self.params {
            if !seen.insert(p.name()) {
                errs.push(format!("duplicate param `{}`", p.name()));
            }
            match p {
                ParamSpec::Buffer {
                    name,
                    dtype,
                    shape,
                    access,
                    elem_invariant,
                    value_range,
                    tolerance,
                    ..
                } => {
                    if shape.is_empty() {
                        errs.push(format!(
                            "buffer `{name}` must declare at least one dimension"
                        ));
                    }
                    if let Some(r) = value_range {
                        if *access == BufferAccess::Out {
                            errs.push(format!(
                                "buffer `{name}` with value_range must have `in` or `in_out` access"
                            ));
                        }
                        validate_value_range(&format!("buffer `{name}`"), *dtype, *r, &mut errs);
                    }
                    if let Some(t) = tolerance {
                        if *access == BufferAccess::In {
                            errs.push(format!(
                                "buffer `{name}` with tolerance must have `out` or `in_out` access"
                            ));
                        }
                        if !dtype.is_float_or_quant() {
                            errs.push(format!(
                                "buffer `{name}` with tolerance must have a float or quantized dtype, got `{dtype:?}`"
                            ));
                        }
                        validate_error_tolerance(
                            &format!("buffer `{name}`"),
                            *t,
                            self.numerics.mode,
                            &mut errs,
                        );
                    }
                    if let Some(inv) = elem_invariant {
                        if *access != BufferAccess::In {
                            errs.push(format!(
                                "buffer `{name}` with elem_invariant must have `in` access"
                            ));
                        }
                        if !matches!(
                            dtype,
                            SpecDType::U8
                                | SpecDType::U16
                                | SpecDType::U32
                                | SpecDType::I32
                                | SpecDType::U64
                        ) {
                            errs.push(format!(
                                "buffer `{name}` with elem_invariant must have an integer dtype, got `{dtype:?}`"
                            ));
                        }
                        if let BufferElemInvariant::UniqueExcept { value } = inv {
                            let in_range = match dtype {
                                SpecDType::U8 => (0..=i64::from(u8::MAX)).contains(value),
                                SpecDType::U16 => (0..=i64::from(u16::MAX)).contains(value),
                                SpecDType::U32 => (0..=i64::from(u32::MAX)).contains(value),
                                SpecDType::I32 => {
                                    (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(value)
                                }
                                SpecDType::U64 => *value >= 0,
                                _ => true,
                            };
                            if !in_range {
                                errs.push(format!(
                                    "buffer `{name}` UniqueExcept value ({value}) out of range for `{dtype:?}`"
                                ));
                            }
                        }
                    }
                    let mut parsed_dims = Vec::with_capacity(shape.len());
                    let mut shape_ok = !shape.is_empty();
                    for tok in shape {
                        match ShapeDimExpr::parse(tok) {
                            Ok(expr) => {
                                if let Err(msg) = expr.validate(&self.dims, false) {
                                    errs.push(format!(
                                        "buffer `{name}` invalid dimension `{tok}`: {msg}"
                                    ));
                                    shape_ok = false;
                                } else {
                                    parsed_dims.push(expr.simplify(&self.dims));
                                }
                            }
                            Err(msg) => {
                                errs.push(format!(
                                    "buffer `{name}` failed to parse dimension `{tok}`: {msg}"
                                ));
                                shape_ok = false;
                            }
                        }
                    }
                    if shape_ok {
                        declared_buffers.insert(name.clone(), (parsed_dims.clone(), *dtype));
                    }
                    match access {
                        BufferAccess::In => {
                            available_tensors.insert(name.clone());
                            if shape_ok {
                                let mut logical = parsed_dims;
                                if *dtype == SpecDType::E2m1x2
                                    && let Some(last) = logical.last_mut()
                                {
                                    *last = ShapeDimExpr::Mul(
                                        Box::new(ShapeDimExpr::Const(2)),
                                        Box::new(last.clone()),
                                    )
                                    .simplify(&self.dims);
                                }
                                shapes.insert(
                                    name.clone(),
                                    InferredShape {
                                        dims: logical,
                                        from_legacy_reduce_1d: false,
                                    },
                                );
                            }
                        }
                        BufferAccess::InOut => {
                            available_tensors.insert(name.clone());
                            writable_outputs.insert(name.clone());
                            inout_buffers.insert(name.clone());
                            if shape_ok {
                                let mut logical = parsed_dims;
                                if *dtype == SpecDType::E2m1x2
                                    && let Some(last) = logical.last_mut()
                                {
                                    *last = ShapeDimExpr::Mul(
                                        Box::new(ShapeDimExpr::Const(2)),
                                        Box::new(last.clone()),
                                    )
                                    .simplify(&self.dims);
                                }
                                shapes.insert(
                                    name.clone(),
                                    InferredShape {
                                        dims: logical,
                                        from_legacy_reduce_1d: false,
                                    },
                                );
                            }
                        }
                        BufferAccess::Out => {
                            writable_outputs.insert(name.clone());
                        }
                    }
                }
                ParamSpec::Scalar {
                    name,
                    dtype,
                    binds_dim,
                    positive,
                    value_range,
                } => {
                    available_tensors.insert(name.clone());
                    shapes.insert(
                        name.clone(),
                        InferredShape {
                            dims: vec![ShapeDimExpr::Const(1)],
                            from_legacy_reduce_1d: false,
                        },
                    );
                    if let Some(d) = binds_dim
                        && !self.dims.contains_key(d)
                    {
                        errs.push(format!("scalar `{name}` binds undeclared dim `{d}`"));
                    }
                    if let Some(r) = value_range {
                        validate_value_range(&format!("scalar `{name}`"), *dtype, *r, &mut errs);
                        if *positive {
                            if r.min.is_finite() && r.min <= 0.0 {
                                errs.push(format!(
                                    "positive scalar `{name}` value_range min ({}) must be > 0",
                                    r.min
                                ));
                            }
                            if r.max.is_finite() && r.max <= 0.0 {
                                errs.push(format!(
                                    "positive scalar `{name}` value_range max ({}) must be > 0",
                                    r.max
                                ));
                            }
                        }
                    }
                }
            }
        }

        if self.math.is_empty() {
            errs.push("math DAG must contain at least one TensorNode".to_string());
        }

        // Validate topological order (acyclic DAG), multi-output uniqueness, and symbolic N-D shapes.
        let mut produced = BTreeSet::<String>::new();
        for (idx, node) in self.math.iter().enumerate() {
            let inputs = node.input_names();

            let mut all_inputs_bound = true;
            for inp in &inputs {
                if !available_tensors.contains(*inp) {
                    errs.push(format!(
                        "math[{idx}] references unbound or cyclic tensor `{inp}`"
                    ));
                    all_inputs_bound = false;
                }
            }

            let out_ports = node.output_ports();
            if out_ports.is_empty() {
                errs.push(format!(
                    "math[{idx}] must declare at least one output tensor"
                ));
            }

            let mut inferred_outputs: Vec<(String, OutputPort, InferredShape)> = Vec::new();
            match node {
                TensorNode::Pointwise {
                    out,
                    func,
                    inputs: in_names,
                    const_f64,
                } => {
                    let arity_ok = match func {
                        PointwiseOp::Rsqrt
                        | PointwiseOp::Exp
                        | PointwiseOp::Tanh
                        | PointwiseOp::Silu
                        | PointwiseOp::CastBf16
                        | PointwiseOp::Softcap
                        | PointwiseOp::Scale
                        | PointwiseOp::Neg
                        | PointwiseOp::Abs
                        | PointwiseOp::Sqrt
                        | PointwiseOp::Log
                        | PointwiseOp::Sin
                        | PointwiseOp::Cos
                        | PointwiseOp::Sigmoid
                        | PointwiseOp::Gelu
                        | PointwiseOp::CastF16
                        | PointwiseOp::CastF32 => in_names.len() == 1,
                        PointwiseOp::Add
                        | PointwiseOp::Sub
                        | PointwiseOp::Mul
                        | PointwiseOp::Div
                        | PointwiseOp::Max
                        | PointwiseOp::Min
                        | PointwiseOp::FloorDiv
                        | PointwiseOp::Mod
                        | PointwiseOp::CmpEq
                        | PointwiseOp::CmpLt
                        | PointwiseOp::CmpLe => {
                            in_names.len() == 2 || (in_names.len() == 1 && const_f64.is_some())
                        }
                        PointwiseOp::Where => {
                            in_names.len() == 3 || (in_names.len() == 2 && const_f64.is_some())
                        }
                    };
                    if !arity_ok {
                        errs.push(format!(
                            "math[{idx}] Pointwise `{out}` ({func:?}) has invalid input count {}",
                            in_names.len()
                        ));
                    } else if all_inputs_bound {
                        let in_shapes: Vec<&InferredShape> =
                            in_names.iter().filter_map(|n| shapes.get(n)).collect();
                        if in_shapes.len() == in_names.len() {
                            match broadcast_inferred_shapes(&in_shapes, &self.dims) {
                                Ok(sh) => {
                                    inferred_outputs.push((out.clone(), OutputPort::Primary, sh));
                                }
                                Err(msg) => {
                                    errs.push(format!("math[{idx}] Pointwise `{out}`: {msg}"))
                                }
                            }
                        }
                    }
                }
                TensorNode::Reduce {
                    out,
                    input,
                    axis,
                    keepdims,
                    ..
                } => {
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        match normalize_axis(axis.unwrap_or(-1), in_sh.dims.len()) {
                            Ok(ax) => {
                                let (out_dims, legacy_1d) = if *keepdims {
                                    let mut d = in_sh.dims.clone();
                                    d[ax] = ShapeDimExpr::Const(1);
                                    (d, false)
                                } else {
                                    let mut d = in_sh.dims.clone();
                                    d.remove(ax);
                                    if d.is_empty() {
                                        (vec![ShapeDimExpr::Const(1)], false)
                                    } else {
                                        let is_legacy = axis.is_none() && in_sh.dims.len() == 2;
                                        (d, is_legacy)
                                    }
                                };
                                inferred_outputs.push((
                                    out.clone(),
                                    OutputPort::Primary,
                                    InferredShape {
                                        dims: out_dims,
                                        from_legacy_reduce_1d: legacy_1d,
                                    },
                                ));
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Reduce `{out}`: {msg}")),
                        }
                    }
                }
                TensorNode::Contract {
                    out,
                    lhs,
                    rhs,
                    transpose_rhs,
                    lhs_index,
                    rhs_index,
                } => {
                    if all_inputs_bound
                        && let (Some(l_sh), Some(r_sh)) = (shapes.get(lhs), shapes.get(rhs))
                    {
                        if lhs_index.is_some() || rhs_index.is_some() {
                            // Grouped / indexed contraction.
                            let mut ok = true;
                            let mut prefix_dims: Option<Vec<ShapeDimExpr>> = None;
                            let l_k = if let Some(li_name) = lhs_index {
                                if l_sh.dims.len() != 2 {
                                    errs.push(format!(
                                        "math[{idx}] indexed Contract `{out}` lhs `{lhs}` must be 2D when lhs_index is set"
                                    ));
                                    ok = false;
                                    None
                                } else {
                                    if let Some(li_sh) = shapes.get(li_name) {
                                        prefix_dims = Some(li_sh.dims.clone());
                                    }
                                    Some(l_sh.dims[1].clone())
                                }
                            } else if l_sh.dims.len() < 2 {
                                errs.push(format!(
                                    "math[{idx}] indexed Contract `{out}` lhs `{lhs}` must have rank >= 2"
                                ));
                                ok = false;
                                None
                            } else {
                                prefix_dims = Some(l_sh.dims[..l_sh.dims.len() - 1].to_vec());
                                l_sh.dims.last().cloned()
                            };

                            let (r_k, r_n) = if let Some(ri_name) = rhs_index {
                                if r_sh.dims.len() != 3 {
                                    errs.push(format!(
                                        "math[{idx}] indexed Contract `{out}` rhs `{rhs}` must be 3D [E, K, N] or [E, N, K] when rhs_index is set"
                                    ));
                                    ok = false;
                                    (None, None)
                                } else {
                                    if let Some(ri_sh) = shapes.get(ri_name) {
                                        if let Some(ref p) = prefix_dims {
                                            if !shapes_equal(p, &ri_sh.dims, &self.dims) {
                                                errs.push(format!(
                                                    "math[{idx}] indexed Contract `{out}` prefix shape disagrees with rhs_index `{ri_name}`"
                                                ));
                                                ok = false;
                                            }
                                        } else {
                                            prefix_dims = Some(ri_sh.dims.clone());
                                        }
                                    }
                                    if *transpose_rhs {
                                        (Some(r_sh.dims[2].clone()), Some(r_sh.dims[1].clone()))
                                    } else {
                                        (Some(r_sh.dims[1].clone()), Some(r_sh.dims[2].clone()))
                                    }
                                }
                            } else if r_sh.dims.len() != 2 {
                                errs.push(format!(
                                    "math[{idx}] indexed Contract `{out}` rhs `{rhs}` must be 2D when rhs_index is unset"
                                ));
                                ok = false;
                                (None, None)
                            } else if *transpose_rhs {
                                (Some(r_sh.dims[1].clone()), Some(r_sh.dims[0].clone()))
                            } else {
                                (Some(r_sh.dims[0].clone()), Some(r_sh.dims[1].clone()))
                            };

                            if let (Some(lk), Some(rk)) = (&l_k, &r_k)
                                && !dim_exprs_equivalent(lk, rk, &self.dims)
                            {
                                errs.push(format!(
                                    "math[{idx}] indexed Contract `{out}` inner dim mismatch: lhs K=`{lk}` vs rhs K=`{rk}`"
                                ));
                                ok = false;
                            }
                            if ok && let (Some(mut out_dims), Some(n_dim)) = (prefix_dims, r_n) {
                                out_dims.push(n_dim);
                                inferred_outputs.push((
                                    out.clone(),
                                    OutputPort::Primary,
                                    InferredShape {
                                        dims: out_dims,
                                        from_legacy_reduce_1d: false,
                                    },
                                ));
                            }
                        } else {
                            // Standard 1D/2D or N-D batched contraction.
                            let l_rank = l_sh.dims.len();
                            let r_rank = r_sh.dims.len();
                            if r_rank < 2 {
                                errs.push(format!(
                                    "math[{idx}] Contract `{out}` rhs `{rhs}` must have rank >= 2"
                                ));
                            } else if l_rank == 1 && r_rank == 2 {
                                let lk = &l_sh.dims[0];
                                let (rk, rn) = if *transpose_rhs {
                                    (&r_sh.dims[1], &r_sh.dims[0])
                                } else {
                                    (&r_sh.dims[0], &r_sh.dims[1])
                                };
                                if !dim_exprs_equivalent(lk, rk, &self.dims) {
                                    errs.push(format!(
                                        "math[{idx}] Contract `{out}` inner dim mismatch: lhs K=`{lk}` vs rhs K=`{rk}`"
                                    ));
                                } else {
                                    inferred_outputs.push((
                                        out.clone(),
                                        OutputPort::Primary,
                                        InferredShape {
                                            dims: vec![ShapeDimExpr::Const(1), rn.clone()],
                                            from_legacy_reduce_1d: false,
                                        },
                                    ));
                                }
                            } else if l_rank < 2 {
                                errs.push(format!(
                                    "math[{idx}] Contract `{out}` lhs `{lhs}` rank {l_rank} incompatible with rhs rank {r_rank}"
                                ));
                            } else {
                                let lm = &l_sh.dims[l_rank - 2];
                                let lk = &l_sh.dims[l_rank - 1];
                                let (rk, rn) = if *transpose_rhs {
                                    (&r_sh.dims[r_rank - 1], &r_sh.dims[r_rank - 2])
                                } else {
                                    (&r_sh.dims[r_rank - 2], &r_sh.dims[r_rank - 1])
                                };
                                if !dim_exprs_equivalent(lk, rk, &self.dims) {
                                    errs.push(format!(
                                        "math[{idx}] Contract `{out}` inner dim mismatch: lhs K=`{lk}` vs rhs K=`{rk}`"
                                    ));
                                } else {
                                    let l_batch = &l_sh.dims[..l_rank - 2];
                                    let r_batch = &r_sh.dims[..r_rank - 2];
                                    let batch_res = if l_batch.is_empty() && r_batch.is_empty() {
                                        Ok(Vec::new())
                                    } else {
                                        let lb = InferredShape {
                                            dims: if l_batch.is_empty() {
                                                vec![ShapeDimExpr::Const(1)]
                                            } else {
                                                l_batch.to_vec()
                                            },
                                            from_legacy_reduce_1d: false,
                                        };
                                        let rb = InferredShape {
                                            dims: if r_batch.is_empty() {
                                                vec![ShapeDimExpr::Const(1)]
                                            } else {
                                                r_batch.to_vec()
                                            },
                                            from_legacy_reduce_1d: false,
                                        };
                                        broadcast_inferred_shapes(&[&lb, &rb], &self.dims)
                                            .map(|b| b.dims)
                                    };
                                    match batch_res {
                                        Ok(mut out_dims) => {
                                            out_dims.push(lm.clone());
                                            out_dims.push(rn.clone());
                                            inferred_outputs.push((
                                                out.clone(),
                                                OutputPort::Primary,
                                                InferredShape {
                                                    dims: out_dims,
                                                    from_legacy_reduce_1d: false,
                                                },
                                            ));
                                        }
                                        Err(msg) => errs.push(format!(
                                            "math[{idx}] Contract `{out}` batch broadcast: {msg}"
                                        )),
                                    }
                                }
                            }
                        }
                    }
                }
                TensorNode::Dequant {
                    out,
                    codes,
                    scales,
                    format,
                    tensor_scale,
                } => {
                    if all_inputs_bound
                        && let (Some(c_sh), Some(s_sh)) = (shapes.get(codes), shapes.get(scales))
                    {
                        let mut ok = true;
                        if c_sh.dims.len() < 2 {
                            errs.push(format!(
                                "math[{idx}] Dequant `{out}` codes `{codes}` must have rank >= 2"
                            ));
                            ok = false;
                        }
                        if ok {
                            let block_size = match format {
                                BlockQuantFormat::Nvfp4Ue4m3B16 => 16u64,
                                BlockQuantFormat::Mxfp8Ue8m0B32 => 32u64,
                            };
                            let mut expected_scales = c_sh.dims.clone();
                            if let Some(last) = expected_scales.last_mut() {
                                *last = ShapeDimExpr::CeilDiv(Box::new(last.clone()), block_size)
                                    .simplify(&self.dims);
                            }
                            if !shapes_equal(&s_sh.dims, &expected_scales, &self.dims) {
                                errs.push(format!(
                                    "math[{idx}] Dequant `{out}` scales `{scales}` shape disagrees with expected block-scale shape"
                                ));
                                ok = false;
                            }
                            if let Some(ts_name) = tensor_scale
                                && let Some(ts_sh) = shapes.get(ts_name)
                                && let Err(msg) =
                                    check_dequant_tensor_scale(ts_sh, &c_sh.dims, &self.dims)
                            {
                                errs.push(format!("math[{idx}] Dequant `{out}`: {msg}"));
                                ok = false;
                            }
                        }
                        if ok {
                            inferred_outputs.push((
                                out.clone(),
                                OutputPort::Primary,
                                InferredShape {
                                    dims: c_sh.dims.clone(),
                                    from_legacy_reduce_1d: false,
                                },
                            ));
                        }
                    }
                }
                TensorNode::Attention {
                    out,
                    q,
                    k,
                    v,
                    scale,
                    out_lse,
                    page_table,
                    kv_lens,
                    score_softcap,
                    sinks,
                    varlen_cu_seqlens,
                    ..
                } => {
                    let mut ok = true;
                    if !scale.is_finite() {
                        errs.push(format!(
                            "math[{idx}] Attention `{out}` scale must be finite"
                        ));
                        ok = false;
                    }
                    if let Some(cap) = score_softcap
                        && (!cap.is_finite() || *cap <= 0.0)
                    {
                        errs.push(format!(
                            "math[{idx}] Attention `{out}` score_softcap must be finite and > 0"
                        ));
                        ok = false;
                    }
                    if all_inputs_bound
                        && let (Some(q_sh), Some(k_sh), Some(v_sh)) =
                            (shapes.get(q), shapes.get(k), shapes.get(v))
                    {
                        let q_rank = q_sh.dims.len();
                        let k_rank = k_sh.dims.len();
                        let v_rank = v_sh.dims.len();
                        if let Some(pt_name) = page_table {
                            if let Some(pt_sh) = shapes.get(pt_name) {
                                if pt_sh.dims.len() != 2 {
                                    errs.push(format!(
                                        "math[{idx}] Attention `{out}` page_table `{pt_name}` must be 2D [B, max_pages]"
                                    ));
                                    ok = false;
                                }
                                if !(q_rank == 3 || q_rank == 4) {
                                    errs.push(format!(
                                        "math[{idx}] paged Attention `{out}` q `{q}` must be 3D or 4D"
                                    ));
                                    ok = false;
                                }
                                if k_rank != 4 || v_rank != 4 {
                                    errs.push(format!(
                                        "math[{idx}] paged Attention `{out}` k/v must be 4D [num_pages, page_size, H_kv, D]"
                                    ));
                                    ok = false;
                                }
                                if ok {
                                    if !shapes_equal(&k_sh.dims[..3], &v_sh.dims[..3], &self.dims) {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` k and v leading dims must match"
                                        ));
                                        ok = false;
                                    }
                                    if !dim_exprs_equivalent(
                                        &q_sh.dims[q_rank - 1],
                                        &k_sh.dims[3],
                                        &self.dims,
                                    ) {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` head dim mismatch between q and k"
                                        ));
                                        ok = false;
                                    }
                                    if let Err(msg) = check_head_divisibility(
                                        &q_sh.dims[1],
                                        &k_sh.dims[2],
                                        &self.dims,
                                    ) {
                                        errs.push(format!("math[{idx}] Attention `{out}`: {msg}"));
                                        ok = false;
                                    }
                                    if (q_rank == 4 || varlen_cu_seqlens.is_none())
                                        && !dim_exprs_equivalent(
                                            &q_sh.dims[0],
                                            &pt_sh.dims[0],
                                            &self.dims,
                                        )
                                    {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` q batch dim disagrees with page_table batch dim"
                                        ));
                                        ok = false;
                                    }
                                    if let Some(kl_name) = kv_lens
                                        && let Some(kl_sh) = shapes.get(kl_name)
                                        && (kl_sh.dims.len() != 1
                                            || !dim_exprs_equivalent(
                                                &kl_sh.dims[0],
                                                &pt_sh.dims[0],
                                                &self.dims,
                                            ))
                                    {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` kv_lens `{kl_name}` must be 1D [B]"
                                        ));
                                        ok = false;
                                    }
                                }
                            }
                        } else {
                            if !(q_rank == 2 || q_rank == 3 || q_rank == 4) {
                                errs.push(format!(
                                    "math[{idx}] Attention `{out}` q `{q}` must have rank 2, 3, or 4"
                                ));
                                ok = false;
                            }
                            if k_rank != q_rank || v_rank != q_rank {
                                errs.push(format!(
                                    "math[{idx}] Attention `{out}` q/k/v ranks must match (got {q_rank}, {k_rank}, {v_rank})"
                                ));
                                ok = false;
                            }
                            if ok {
                                if !dim_exprs_equivalent(
                                    &q_sh.dims[q_rank - 1],
                                    &k_sh.dims[k_rank - 1],
                                    &self.dims,
                                ) {
                                    errs.push(format!(
                                        "math[{idx}] Attention `{out}` head dim mismatch between q and k"
                                    ));
                                    ok = false;
                                }
                                match q_rank {
                                    2 => {
                                        if !dim_exprs_equivalent(
                                            &k_sh.dims[0],
                                            &v_sh.dims[0],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` k and v sequence length mismatch"
                                            ));
                                            ok = false;
                                        }
                                    }
                                    3 => {
                                        if !shapes_equal(
                                            &k_sh.dims[..2],
                                            &v_sh.dims[..2],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` k and v [T_kv, H_kv] mismatch"
                                            ));
                                            ok = false;
                                        }
                                        if let Err(msg) = check_head_divisibility(
                                            &q_sh.dims[1],
                                            &k_sh.dims[1],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}`: {msg}"
                                            ));
                                            ok = false;
                                        }
                                    }
                                    4 => {
                                        if !dim_exprs_equivalent(
                                            &q_sh.dims[0],
                                            &k_sh.dims[0],
                                            &self.dims,
                                        ) || !shapes_equal(
                                            &k_sh.dims[..3],
                                            &v_sh.dims[..3],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` 4D q/k/v batch or kv shape mismatch"
                                            ));
                                            ok = false;
                                        }
                                        if let Err(msg) = check_head_divisibility(
                                            &q_sh.dims[1],
                                            &k_sh.dims[1],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}`: {msg}"
                                            ));
                                            ok = false;
                                        }
                                        if let Some(kl_name) = kv_lens
                                            && let Some(kl_sh) = shapes.get(kl_name)
                                            && (kl_sh.dims.len() != 1
                                                || !dim_exprs_equivalent(
                                                    &kl_sh.dims[0],
                                                    &q_sh.dims[0],
                                                    &self.dims,
                                                ))
                                        {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` kv_lens `{kl_name}` must be 1D [B]"
                                            ));
                                            ok = false;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }

                        if ok
                            && let Some(snk_name) = sinks
                            && let Some(snk_sh) = shapes.get(snk_name)
                        {
                            let expected_h = if q_rank == 2 {
                                ShapeDimExpr::Const(1)
                            } else {
                                q_sh.dims[1].clone()
                            };
                            if snk_sh.dims.len() != 1
                                || !dim_exprs_equivalent(&snk_sh.dims[0], &expected_h, &self.dims)
                            {
                                errs.push(format!(
                                    "math[{idx}] Attention `{out}` sinks `{snk_name}` must have shape [{expected_h}]"
                                ));
                                ok = false;
                            }
                        }

                        if ok {
                            let mut out_dims = q_sh.dims.clone();
                            if let (Some(last_out), Some(v_last)) =
                                (out_dims.last_mut(), v_sh.dims.last())
                            {
                                *last_out = v_last.clone();
                            }
                            inferred_outputs.push((
                                out.clone(),
                                OutputPort::Primary,
                                InferredShape {
                                    dims: out_dims,
                                    from_legacy_reduce_1d: false,
                                },
                            ));
                            if let Some(lse_name) = out_lse {
                                inferred_outputs.push((
                                    lse_name.clone(),
                                    OutputPort::Lse,
                                    InferredShape {
                                        dims: q_sh.dims[..q_rank - 1].to_vec(),
                                        from_legacy_reduce_1d: false,
                                    },
                                ));
                            }
                        }
                    }
                }
                TensorNode::CausalConv1d {
                    out,
                    state_inout,
                    input,
                    slot_ids,
                    window,
                    null_slot_id,
                    ..
                } => {
                    if *window == 0 {
                        errs.push(format!("math[{idx}] CausalConv1d window must be >= 1"));
                    }
                    if !inout_buffers.contains(state_inout) {
                        errs.push(format!(
                            "math[{idx}] CausalConv1d state_inout `{state_inout}` must be an `in_out` buffer"
                        ));
                    }
                    if let Some(ParamSpec::Buffer {
                        dtype,
                        access,
                        elem_invariant,
                        ..
                    }) = self.params.iter().find(|p| p.name() == slot_ids)
                    {
                        if *access != BufferAccess::In
                            || !matches!(
                                dtype,
                                SpecDType::U8
                                    | SpecDType::U16
                                    | SpecDType::U32
                                    | SpecDType::I32
                                    | SpecDType::U64
                            )
                        {
                            errs.push(format!(
                                "math[{idx}] CausalConv1d slot_ids `{slot_ids}` must be an `in` integer buffer"
                            ));
                        }
                        if let Some(BufferElemInvariant::UniqueExcept { value }) = elem_invariant
                            && *value != i64::from(*null_slot_id)
                        {
                            errs.push(format!(
                                "math[{idx}] CausalConv1d slot_ids `{slot_ids}` elem_invariant value ({value}) conflicts with null_slot_id ({null_slot_id})"
                            ));
                        }
                    }
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        inferred_outputs.push((
                            out.clone(),
                            OutputPort::Primary,
                            InferredShape {
                                dims: in_sh.dims.clone(),
                                from_legacy_reduce_1d: false,
                            },
                        ));
                    }
                }
                TensorNode::Gather {
                    out,
                    table,
                    indices,
                    axis,
                    batch_dims,
                } => {
                    if all_inputs_bound
                        && let (Some(t_sh), Some(i_sh)) = (shapes.get(table), shapes.get(indices))
                    {
                        match normalize_axis(axis.unwrap_or(0), t_sh.dims.len()) {
                            Ok(ax) => {
                                let mut ok = true;
                                if *batch_dims > ax || *batch_dims > i_sh.dims.len() {
                                    errs.push(format!(
                                        "math[{idx}] Gather `{out}` batch_dims ({batch_dims}) exceeds axis ({ax}) or indices rank ({})",
                                        i_sh.dims.len()
                                    ));
                                    ok = false;
                                } else if !shapes_equal(
                                    &t_sh.dims[..*batch_dims],
                                    &i_sh.dims[..*batch_dims],
                                    &self.dims,
                                ) {
                                    errs.push(format!(
                                        "math[{idx}] Gather `{out}` leading {batch_dims} batch dim(s) disagree between table and indices"
                                    ));
                                    ok = false;
                                }
                                if ok {
                                    let mut out_dims = Vec::new();
                                    out_dims.extend_from_slice(&t_sh.dims[..ax]);
                                    out_dims.extend_from_slice(&i_sh.dims[*batch_dims..]);
                                    out_dims.extend_from_slice(&t_sh.dims[ax + 1..]);
                                    inferred_outputs.push((
                                        out.clone(),
                                        OutputPort::Primary,
                                        InferredShape {
                                            dims: out_dims,
                                            from_legacy_reduce_1d: false,
                                        },
                                    ));
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Gather `{out}`: {msg}")),
                        }
                    }
                }
                TensorNode::Reshape { out, input, shape } => {
                    if shape.is_empty() {
                        errs.push(format!(
                            "math[{idx}] Reshape `{out}` target shape must be non-empty"
                        ));
                    } else {
                        let mut parsed = Vec::with_capacity(shape.len());
                        let mut shape_ok = true;
                        for tok in shape {
                            match ShapeDimExpr::parse(tok) {
                                Ok(expr) => {
                                    if let Err(msg) = expr.validate(&self.dims, false) {
                                        errs.push(format!(
                                            "math[{idx}] Reshape `{out}` dim `{tok}`: {msg}"
                                        ));
                                        shape_ok = false;
                                    } else {
                                        parsed.push(expr.simplify(&self.dims));
                                    }
                                }
                                Err(msg) => {
                                    errs.push(format!(
                                        "math[{idx}] Reshape `{out}` dim `{tok}`: {msg}"
                                    ));
                                    shape_ok = false;
                                }
                            }
                        }
                        if shape_ok && all_inputs_bound {
                            if let Some(in_sh) = shapes.get(input)
                                && !shape_products_compatible(&in_sh.dims, &parsed, &self.dims)
                            {
                                errs.push(format!(
                                    "math[{idx}] Reshape `{out}` target element count disagrees with input `{input}`"
                                ));
                            } else {
                                inferred_outputs.push((
                                    out.clone(),
                                    OutputPort::Primary,
                                    InferredShape {
                                        dims: parsed,
                                        from_legacy_reduce_1d: false,
                                    },
                                ));
                            }
                        }
                    }
                }
                TensorNode::Transpose { out, input, perm } => {
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        let rank = in_sh.dims.len();
                        let mut seen_axes = BTreeSet::new();
                        let valid_perm = perm.len() == rank
                            && perm.iter().all(|&p| p < rank && seen_axes.insert(p));
                        if !valid_perm {
                            errs.push(format!(
                                "math[{idx}] Transpose `{out}` perm {perm:?} is not a valid permutation of 0..{rank}"
                            ));
                        } else {
                            let out_dims = perm.iter().map(|&p| in_sh.dims[p].clone()).collect();
                            inferred_outputs.push((
                                out.clone(),
                                OutputPort::Primary,
                                InferredShape {
                                    dims: out_dims,
                                    from_legacy_reduce_1d: false,
                                },
                            ));
                        }
                    }
                }
                TensorNode::Slice {
                    out,
                    input,
                    axis,
                    start,
                    end,
                } => {
                    let s_res = ShapeDimExpr::parse(start).and_then(|e| {
                        e.validate(&self.dims, true)?;
                        Ok(e.simplify(&self.dims))
                    });
                    let e_res = ShapeDimExpr::parse(end).and_then(|e| {
                        e.validate(&self.dims, false)?;
                        Ok(e.simplify(&self.dims))
                    });
                    let mut ok = true;
                    let s_expr = match s_res {
                        Ok(e) => Some(e),
                        Err(msg) => {
                            errs.push(format!("math[{idx}] Slice `{out}` start `{start}`: {msg}"));
                            ok = false;
                            None
                        }
                    };
                    let e_expr = match e_res {
                        Ok(e) => Some(e),
                        Err(msg) => {
                            errs.push(format!("math[{idx}] Slice `{out}` end `{end}`: {msg}"));
                            ok = false;
                            None
                        }
                    };
                    if ok
                        && all_inputs_bound
                        && let (Some(in_sh), Some(se), Some(ee)) =
                            (shapes.get(input), s_expr, e_expr)
                    {
                        match normalize_axis(*axis, in_sh.dims.len()) {
                            Ok(ax) => {
                                let (e_lo, _) = ee.value_bounds(&self.dims);
                                let (_, d_hi) = in_sh.dims[ax].value_bounds(&self.dims);
                                if let Some(dh) = d_hi
                                    && e_lo > dh
                                {
                                    errs.push(format!(
                                        "math[{idx}] Slice `{out}` end `{end}` exceeds axis {ax} dim `{}`",
                                        in_sh.dims[ax]
                                    ));
                                } else {
                                    match symbolic_sub(&ee, &se, &self.dims) {
                                        Ok(Some(len_expr)) => {
                                            let mut out_dims = in_sh.dims.clone();
                                            out_dims[ax] = len_expr.simplify(&self.dims);
                                            inferred_outputs.push((
                                                out.clone(),
                                                OutputPort::Primary,
                                                InferredShape {
                                                    dims: out_dims,
                                                    from_legacy_reduce_1d: false,
                                                },
                                            ));
                                        }
                                        Ok(None) => {
                                            // Non-linear symbolic slice length; defer exact bound check to eval.
                                        }
                                        Err(msg) => {
                                            errs.push(format!("math[{idx}] Slice `{out}`: {msg}"))
                                        }
                                    }
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Slice `{out}`: {msg}")),
                        }
                    }
                }
                TensorNode::Concat {
                    out,
                    inputs: in_names,
                    axis,
                } => {
                    if in_names.is_empty() {
                        errs.push(format!(
                            "math[{idx}] Concat `{out}` requires at least one input"
                        ));
                    } else if all_inputs_bound {
                        let in_shapes: Vec<&InferredShape> =
                            in_names.iter().filter_map(|n| shapes.get(n)).collect();
                        if in_shapes.len() == in_names.len() {
                            let rank = in_shapes[0].dims.len();
                            match normalize_axis(*axis, rank) {
                                Ok(ax) => {
                                    let mut ok = true;
                                    for (i, sh) in in_shapes.iter().enumerate().skip(1) {
                                        if sh.dims.len() != rank {
                                            errs.push(format!(
                                                "math[{idx}] Concat `{out}` input[{i}] rank ({}) disagrees with input[0] rank ({rank})",
                                                sh.dims.len()
                                            ));
                                            ok = false;
                                        } else {
                                            for d in 0..rank {
                                                if d != ax
                                                    && !dim_exprs_equivalent(
                                                        &in_shapes[0].dims[d],
                                                        &sh.dims[d],
                                                        &self.dims,
                                                    )
                                                {
                                                    errs.push(format!(
                                                        "math[{idx}] Concat `{out}` non-concat axis {d} dim mismatch: `{}` vs `{}`",
                                                        in_shapes[0].dims[d], sh.dims[d]
                                                    ));
                                                    ok = false;
                                                }
                                            }
                                        }
                                    }
                                    if ok {
                                        let mut out_dims = in_shapes[0].dims.clone();
                                        let sum_expr = ShapeDimExpr::Add(
                                            in_shapes.iter().map(|s| s.dims[ax].clone()).collect(),
                                        )
                                        .simplify(&self.dims);
                                        out_dims[ax] = sum_expr;
                                        inferred_outputs.push((
                                            out.clone(),
                                            OutputPort::Primary,
                                            InferredShape {
                                                dims: out_dims,
                                                from_legacy_reduce_1d: false,
                                            },
                                        ));
                                    }
                                }
                                Err(msg) => {
                                    errs.push(format!("math[{idx}] Concat `{out}`: {msg}"));
                                }
                            }
                        }
                    }
                }
                TensorNode::Scatter {
                    out,
                    base,
                    indices,
                    values,
                    axis,
                    batch_dims,
                    ..
                } => {
                    if all_inputs_bound
                        && let (Some(b_sh), Some(i_sh), Some(v_sh)) =
                            (shapes.get(base), shapes.get(indices), shapes.get(values))
                    {
                        match normalize_axis(*axis, b_sh.dims.len()) {
                            Ok(ax) => {
                                let mut ok = true;
                                if *batch_dims > ax || *batch_dims > i_sh.dims.len() {
                                    errs.push(format!(
                                        "math[{idx}] Scatter `{out}` batch_dims ({batch_dims}) exceeds axis ({ax}) or indices rank ({})",
                                        i_sh.dims.len()
                                    ));
                                    ok = false;
                                } else {
                                    if !shapes_equal(
                                        &b_sh.dims[..*batch_dims],
                                        &i_sh.dims[..*batch_dims],
                                        &self.dims,
                                    ) {
                                        errs.push(format!(
                                            "math[{idx}] Scatter `{out}` leading {batch_dims} batch dim(s) disagree between base and indices"
                                        ));
                                        ok = false;
                                    }
                                    let mut expected_vals = Vec::new();
                                    expected_vals.extend_from_slice(&b_sh.dims[..ax]);
                                    expected_vals.extend_from_slice(&i_sh.dims[*batch_dims..]);
                                    expected_vals.extend_from_slice(&b_sh.dims[ax + 1..]);
                                    if !shapes_equal(&v_sh.dims, &expected_vals, &self.dims) {
                                        errs.push(format!(
                                            "math[{idx}] Scatter `{out}` values `{values}` shape disagrees with base/indices scatter shape"
                                        ));
                                        ok = false;
                                    }
                                }
                                if ok {
                                    inferred_outputs.push((
                                        out.clone(),
                                        OutputPort::Primary,
                                        InferredShape {
                                            dims: b_sh.dims.clone(),
                                            from_legacy_reduce_1d: false,
                                        },
                                    ));
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Scatter `{out}`: {msg}")),
                        }
                    }
                }
                TensorNode::TopK {
                    out_values,
                    out_indices,
                    input,
                    k,
                    axis,
                    ..
                } => {
                    let k_expr = match ShapeDimExpr::parse(k).and_then(|e| {
                        e.validate(&self.dims, false)?;
                        Ok(e.simplify(&self.dims))
                    }) {
                        Ok(e) => Some(e),
                        Err(msg) => {
                            errs.push(format!("math[{idx}] TopK k `{k}`: {msg}"));
                            None
                        }
                    };
                    if all_inputs_bound && let (Some(in_sh), Some(ke)) = (shapes.get(input), k_expr)
                    {
                        match normalize_axis(*axis, in_sh.dims.len()) {
                            Ok(ax) => {
                                let (k_lo, _) = ke.value_bounds(&self.dims);
                                let (_, d_hi) = in_sh.dims[ax].value_bounds(&self.dims);
                                if let Some(dh) = d_hi
                                    && k_lo > dh
                                {
                                    errs.push(format!(
                                        "math[{idx}] TopK k `{k}` exceeds axis {ax} dim `{}`",
                                        in_sh.dims[ax]
                                    ));
                                } else {
                                    let mut out_dims = in_sh.dims.clone();
                                    out_dims[ax] = ke;
                                    let out_sh = InferredShape {
                                        dims: out_dims,
                                        from_legacy_reduce_1d: false,
                                    };
                                    if let Some(vals) = out_values {
                                        inferred_outputs.push((
                                            vals.clone(),
                                            OutputPort::Primary,
                                            out_sh.clone(),
                                        ));
                                    }
                                    if let Some(idxs) = out_indices {
                                        inferred_outputs.push((
                                            idxs.clone(),
                                            OutputPort::Indices,
                                            out_sh,
                                        ));
                                    }
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] TopK: {msg}")),
                        }
                    }
                }
                TensorNode::Quantize {
                    out_codes,
                    out_scales,
                    out_tensor_scale,
                    input,
                    format,
                } => {
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        if in_sh.dims.len() < 2 {
                            errs.push(format!(
                                "math[{idx}] Quantize `{out_codes}` input `{input}` must have rank >= 2"
                            ));
                        } else {
                            let block_size = match format {
                                BlockQuantFormat::Nvfp4Ue4m3B16 => 16u64,
                                BlockQuantFormat::Mxfp8Ue8m0B32 => 32u64,
                            };
                            inferred_outputs.push((
                                out_codes.clone(),
                                OutputPort::Primary,
                                InferredShape {
                                    dims: in_sh.dims.clone(),
                                    from_legacy_reduce_1d: false,
                                },
                            ));
                            let mut scale_dims = in_sh.dims.clone();
                            if let Some(last) = scale_dims.last_mut() {
                                *last = ShapeDimExpr::CeilDiv(Box::new(last.clone()), block_size)
                                    .simplify(&self.dims);
                            }
                            inferred_outputs.push((
                                out_scales.clone(),
                                OutputPort::Scales,
                                InferredShape {
                                    dims: scale_dims,
                                    from_legacy_reduce_1d: false,
                                },
                            ));
                            if let Some(ts_name) = out_tensor_scale {
                                let mut ts_dims = in_sh.dims.clone();
                                if let Some(last) = ts_dims.last_mut() {
                                    *last = ShapeDimExpr::Const(1);
                                }
                                inferred_outputs.push((
                                    ts_name.clone(),
                                    OutputPort::TensorScale,
                                    InferredShape {
                                        dims: ts_dims,
                                        from_legacy_reduce_1d: false,
                                    },
                                ));
                            }
                        }
                    }
                }
            }

            for (out_name, port) in out_ports {
                if out_name.trim().is_empty() {
                    errs.push(format!("math[{idx}] output name must be non-empty"));
                    continue;
                }
                if !produced.insert(out_name.to_string()) {
                    errs.push(format!("math[{idx}] redefines output tensor `{out_name}`"));
                }
                if available_tensors.contains(out_name) && !writable_outputs.contains(out_name) {
                    errs.push(format!(
                        "math[{idx}] attempts to overwrite read-only input `{out_name}`"
                    ));
                }
                available_tensors.insert(out_name.to_string());
                if let Some((_, _, inf_sh)) = inferred_outputs
                    .iter()
                    .find(|(n, p, _)| n == out_name && *p == port)
                {
                    if let Some((decl_dims, decl_dtype)) = declared_buffers.get(out_name)
                        && let Err(msg) = check_declared_output_shape(
                            out_name,
                            port,
                            inf_sh,
                            decl_dims,
                            *decl_dtype,
                            &self.dims,
                        )
                    {
                        errs.push(format!("math[{idx}] {msg}"));
                    }
                    shapes.insert(out_name.to_string(), inf_sh.clone());
                }
            }
        }

        if errs.is_empty() {
            Ok(shapes)
        } else {
            Err(SpecError {
                message: errs.join("; "),
            })
        }
    }
}

impl LaunchBinding {
    pub fn from_json_str(s: &str) -> Result<Self, SpecError> {
        serde_json::from_str(s).map_err(|e| SpecError {
            message: e.to_string(),
        })
    }
}
