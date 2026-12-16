//! Symbolic arithmetic dimension expressions (`ShapeDimExpr`), linear-form equivalence,
//! shape product compatibility, and N-D shape broadcasting for `OpSpec`.

use super::DimBound;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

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

    /// Rewrites symbolic dimension references according to `rename`.
    pub(crate) fn remap_syms(&self, rename: &BTreeMap<String, String>) -> Self {
        match self {
            Self::Const(v) => Self::Const(*v),
            Self::Sym(s) => Self::Sym(rename.get(s).cloned().unwrap_or_else(|| s.clone())),
            Self::DivConst { sym, divisor } => Self::DivConst {
                sym: rename.get(sym).cloned().unwrap_or_else(|| sym.clone()),
                divisor: *divisor,
            },
            Self::CeilDiv(inner, divisor) => {
                Self::CeilDiv(Box::new(inner.remap_syms(rename)), *divisor)
            }
            Self::Mul(lhs, rhs) => Self::Mul(
                Box::new(lhs.remap_syms(rename)),
                Box::new(rhs.remap_syms(rename)),
            ),
            Self::Add(terms) => Self::Add(terms.iter().map(|t| t.remap_syms(rename)).collect()),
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
pub(super) fn symbolic_sub(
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

pub(crate) fn dim_exprs_equivalent(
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

pub(super) fn shape_products_compatible(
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
/// Tracks `axis0_broadcast_1d` so 1D results produced by a 2D row reduction (`axis: None`,
/// `keepdims: false` on a 2D `[D0, D1]` tensor) broadcast along axis 0 (`[D0, 1]`) when paired
/// with 2D tensors and match `[D0, 1]` declared output buffers, while general N-D tensors follow
/// standard right-aligned NumPy broadcasting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InferredShape {
    pub(crate) dims: Vec<ShapeDimExpr>,
    pub(crate) axis0_broadcast_1d: bool,
}

impl InferredShape {
    pub(crate) fn standard(dims: Vec<ShapeDimExpr>) -> Self {
        Self {
            dims,
            axis0_broadcast_1d: false,
        }
    }

    /// Maps a pointwise result coordinate back to this operand. Both symbolic PTX
    /// lowering and graph partition validation must use the same alignment rule.
    pub(crate) fn broadcast_coords<T: Clone>(
        &self,
        dst: &[T],
        zero: T,
        dims: &BTreeMap<String, DimBound>,
    ) -> Option<Vec<T>> {
        let rank = self.dims.len();
        let start = if dst.len() == 2 && rank == 1 && self.axis0_broadcast_1d {
            0
        } else {
            dst.len().checked_sub(rank)?
        };
        Some(
            self.dims
                .iter()
                .zip(&dst[start..])
                .map(|(dim, coord)| {
                    if dim.simplify(dims) == ShapeDimExpr::Const(1) {
                        zero.clone()
                    } else {
                        coord.clone()
                    }
                })
                .collect(),
        )
    }
}

pub(crate) fn broadcast_inferred_shapes(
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
            if max_rank == 2 && s.dims.len() == 1 && s.axis0_broadcast_1d {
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

    let axis0_broadcast_1d = if inputs.len() == 1 {
        inputs[0].axis0_broadcast_1d
    } else {
        max_rank == 1 && inputs.iter().any(|s| s.axis0_broadcast_1d)
    };

    Ok(InferredShape {
        dims: out_dims,
        axis0_broadcast_1d,
    })
}

pub(crate) fn normalize_axis(axis: isize, rank: usize) -> Result<usize, String> {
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
