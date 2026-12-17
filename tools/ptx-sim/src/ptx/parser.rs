//! Parser for the simulator's Hopper and Blackwell PTX subset.

use super::ast::{
    DataSpace, Operand, PredGuard, PtxDataDecl, PtxEntry, PtxFunc, PtxInst, PtxModule, PtxParam,
    PtxRegDecl, PtxScopeBlock, PtxSmemDecl, PtxStmt, PtxTarget, is_ptx_storage_dtype,
    ptx_type_bytes,
};
use std::fmt;

/// Structured PTX parse error with 1-based line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: u32,
    pub message: String,
}

impl ParseError {
    pub(super) fn new(line: u32, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ptx:{}: {}", self.line, self.message)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    StrLit(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Comma,
    Semicolon,
    Colon,
    Equals,
    Plus,
    Minus,
    At,
    Bang,
    Pipe,
}

#[derive(Clone, Debug)]
struct Tok {
    line: u32,
    kind: TokKind,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, Vec<ParseError>> {
    let mut toks = Vec::new();
    let mut errs = Vec::new();
    let bytes = src.as_bytes();
    let mut i: usize = 0;
    let mut line: u32 = 1;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                errs.push(ParseError {
                    line,
                    message: "unterminated block comment".to_string(),
                });
                break;
            }
            continue;
        }
        if b == b'"' {
            let start_line = line;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\n' {
                    line += 1;
                }
                if c == b'\\' && i + 1 < bytes.len() {
                    s.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                s.push(c as char);
                i += 1;
            }
            if !closed {
                errs.push(ParseError {
                    line: start_line,
                    message: "unterminated string literal".to_string(),
                });
                break;
            }
            toks.push(Tok {
                line: start_line,
                kind: TokKind::StrLit(s),
            });
            continue;
        }

        let single = match b {
            b'(' => Some(TokKind::LParen),
            b')' => Some(TokKind::RParen),
            b'{' => Some(TokKind::LBrace),
            b'}' => Some(TokKind::RBrace),
            b'[' => Some(TokKind::LBracket),
            b']' => Some(TokKind::RBracket),
            b'<' => Some(TokKind::LAngle),
            b'>' => Some(TokKind::RAngle),
            b',' => Some(TokKind::Comma),
            b';' => Some(TokKind::Semicolon),
            b'=' => Some(TokKind::Equals),
            b':' => {
                // Keep `::` inside PTX modifiers like `kind::mxf4nvf4`, `shared::cta`, `L2::256B`.
                if i + 1 < bytes.len() && bytes[i + 1] == b':' {
                    None
                } else {
                    Some(TokKind::Colon)
                }
            }
            b'+' => Some(TokKind::Plus),
            b'-' => Some(TokKind::Minus),
            b'@' => Some(TokKind::At),
            b'!' => Some(TokKind::Bang),
            b'|' => Some(TokKind::Pipe),
            _ => None,
        };
        if let Some(kind) = single {
            toks.push(Tok { line, kind });
            i += 1;
            continue;
        }

        // Parse PTX word/dotted mnemonic/register/numeric literal (supports `::` inside tokens).
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'%' | b'$') {
                i += 1;
            } else if c == b':' && i + 1 < bytes.len() && bytes[i + 1] == b':' {
                i += 2;
            } else {
                break;
            }
        }
        if i == start {
            errs.push(ParseError {
                line,
                message: format!("unexpected character `{}`", b as char),
            });
            i += 1;
            continue;
        }
        let text = String::from_utf8_lossy(&bytes[start..i]).into_owned();
        toks.push(Tok {
            line,
            kind: TokKind::Ident(text),
        });
    }

    if errs.is_empty() { Ok(toks) } else { Err(errs) }
}

fn append_type_word(dtype: &mut String, word: &str) {
    if dtype.is_empty() {
        dtype.push_str(word.strip_prefix('.').unwrap_or(word));
    } else {
        dtype.push(' ');
        dtype.push_str(word);
    }
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    errors: Vec<ParseError>,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_offset(&self, n: usize) -> Option<&Tok> {
        self.toks.get(self.pos + n)
    }

    fn cur_line(&self) -> u32 {
        self.peek()
            .map(|t| t.line)
            .or_else(|| self.toks.last().map(|t| t.line))
            .unwrap_or(1)
    }

    fn next(&mut self) -> Option<Tok> {
        let tok = self.toks.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, expected: &TokKind) -> bool {
        if self.peek().is_some_and(|t| &t.kind == expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self, ctx: &str) -> Option<String> {
        // Consume even unexpected punctuation so scope recovery always advances.
        match self.next() {
            Some(Tok {
                kind: TokKind::Ident(s),
                ..
            }) => Some(s),
            other => {
                let line = other
                    .as_ref()
                    .map(|t| t.line)
                    .unwrap_or_else(|| self.cur_line());
                self.errors.push(ParseError {
                    line,
                    message: format!("expected {ctx}"),
                });
                None
            }
        }
    }

    fn expect_u32(&mut self, ctx: &str) -> Option<u32> {
        let line = self.cur_line();
        let s = self.expect_ident(ctx)?;
        match parse_i64_literal(&s) {
            Some(v) if v >= 0 && v <= i64::from(u32::MAX) => Some(v as u32),
            _ => {
                self.errors.push(ParseError {
                    line,
                    message: format!("invalid u32 literal `{s}` in {ctx}"),
                });
                None
            }
        }
    }

    fn sync_to_semicolon(&mut self) {
        while let Some(tok) = self.next() {
            if tok.kind == TokKind::Semicolon {
                break;
            }
        }
    }

    fn parse_module(&mut self) -> PtxModule {
        let mut version = String::new();
        let mut target = PtxTarget::Other(String::new());
        let mut address_size = None;
        let mut extern_shared = Vec::new();
        let mut data_decls = Vec::new();
        let mut funcs = Vec::new();
        let mut entries = Vec::new();

        while let Some(tok) = self.peek().cloned() {
            match &tok.kind {
                TokKind::Ident(word) if word == ".version" => {
                    if !version.is_empty() {
                        self.errors
                            .push(ParseError::new(tok.line, "duplicate `.version` directive"));
                    }
                    self.pos += 1;
                    if let Some(v) = self.expect_ident(".version value") {
                        version = v;
                    }
                }
                TokKind::Ident(word) if word == ".target" => {
                    if !matches!(&target, PtxTarget::Other(s) if s.is_empty()) {
                        self.errors
                            .push(ParseError::new(tok.line, "duplicate `.target` directive"));
                    }
                    self.pos += 1;
                    if let Some(t) = self.expect_ident(".target arch") {
                        target = match t.as_str() {
                            "sm_90" => PtxTarget::Sm90,
                            "sm_90a" => PtxTarget::Sm90a,
                            "sm_120" => PtxTarget::Sm120,
                            "sm_120a" => PtxTarget::Sm120a,
                            _ => PtxTarget::Other(t),
                        };
                    }
                    if self.eat(&TokKind::Comma) {
                        self.errors.push(ParseError::new(
                            tok.line,
                            "unsupported PTX target qualifier",
                        ));
                    }
                }
                TokKind::Ident(word) if word == ".address_size" => {
                    if address_size.is_some() {
                        self.errors.push(ParseError::new(
                            tok.line,
                            "duplicate `.address_size` directive",
                        ));
                    }
                    self.pos += 1;
                    address_size = self.expect_u32(".address_size");
                    if let Some(size) = address_size
                        && size != 64
                    {
                        self.errors.push(ParseError::new(
                            tok.line,
                            format!("simulator requires 64-bit addresses, got {size}"),
                        ));
                    }
                }
                TokKind::Ident(word)
                    if matches!(
                        word.as_str(),
                        ".visible"
                            | ".extern"
                            | ".entry"
                            | ".func"
                            | ".shared"
                            | ".const"
                            | ".global"
                    ) =>
                {
                    let mut is_extern = false;
                    while let Some(Tok {
                        kind: TokKind::Ident(q),
                        ..
                    }) = self.peek().cloned()
                    {
                        match q.as_str() {
                            ".visible" => {
                                self.pos += 1;
                            }
                            ".extern" => {
                                is_extern = true;
                                self.pos += 1;
                            }
                            _ => break,
                        }
                    }
                    match self.peek().cloned() {
                        Some(Tok {
                            kind: TokKind::Ident(kw),
                            ..
                        }) if kw == ".shared" => {
                            if let Some(sm) = self.parse_smem_decl(is_extern) {
                                extern_shared.push(sm);
                            }
                        }
                        Some(Tok {
                            kind: TokKind::Ident(kw),
                            ..
                        }) if kw == ".const" || kw == ".global" => {
                            let space = if kw == ".const" {
                                DataSpace::Const
                            } else {
                                DataSpace::Global
                            };
                            if let Some(dd) = self.parse_data_decl(space) {
                                data_decls.push(dd);
                            }
                        }
                        Some(Tok {
                            kind: TokKind::Ident(kw),
                            ..
                        }) if kw == ".func" => {
                            if let Some(func) = self.parse_func(is_extern) {
                                funcs.push(func);
                            }
                        }
                        Some(Tok {
                            kind: TokKind::Ident(kw),
                            ..
                        }) if kw == ".entry" => {
                            if let Some(entry) = self.parse_entry() {
                                entries.push(entry);
                            }
                        }
                        other => {
                            let line = other.as_ref().map(|t| t.line).unwrap_or(tok.line);
                            self.errors.push(ParseError {
                                line,
                                message: format!(
                                    "unexpected top-level declaration after linkage qualifier: {:?}",
                                    other.map(|t| t.kind)
                                ),
                            });
                            if self.peek().is_some() {
                                self.pos += 1;
                            }
                        }
                    }
                }
                TokKind::Ident(word) if word.starts_with('.') => {
                    self.errors.push(ParseError::new(
                        tok.line,
                        format!("unsupported module directive `{word}`"),
                    ));
                    self.pos += 1;
                }
                _ => {
                    self.errors.push(ParseError {
                        line: tok.line,
                        message: format!("unexpected top-level token `{:?}`", tok.kind),
                    });
                    self.pos += 1;
                }
            }
        }

        if version.is_empty() {
            self.errors.push(ParseError {
                line: 1,
                message: "missing `.version` directive".to_string(),
            });
        }
        let supported = match target {
            PtxTarget::Sm90 | PtxTarget::Sm90a => {
                matches!(version.as_bytes(), b"9.0" | [b'8', b'.', b'0'..=b'7'])
            }
            PtxTarget::Sm120 | PtxTarget::Sm120a => matches!(version.as_str(), "8.7" | "9.0"),
            PtxTarget::Other(_) => false,
        };
        if !supported {
            self.errors.push(ParseError::new(
                1,
                format!("unsupported PTX version `{version}` and target `{target}`"),
            ));
        }

        PtxModule {
            version,
            target,
            address_size,
            extern_shared,
            data_decls,
            funcs,
            entries,
        }
    }

    fn parse_smem_decl(&mut self, is_extern: bool) -> Option<PtxSmemDecl> {
        let line = self.cur_line();
        let kw = self.expect_ident(".shared")?;
        if kw != ".shared" {
            self.errors.push(ParseError {
                line,
                message: format!("expected `.shared`, got `{kw}`"),
            });
            self.sync_to_semicolon();
            return None;
        }
        let mut align = None;
        let mut elem_type = String::new();
        loop {
            match self.peek().cloned() {
                Some(Tok {
                    kind: TokKind::Ident(s),
                    ..
                }) if s == ".align" => {
                    self.pos += 1;
                    align = self.expect_u32(".align value");
                }
                Some(Tok {
                    kind: TokKind::Ident(s),
                    ..
                }) if s.starts_with('.') => {
                    self.pos += 1;
                    append_type_word(&mut elem_type, &s);
                }
                _ => break,
            }
        }
        if ptx_type_bytes(&elem_type).is_none() {
            self.errors.push(ParseError::new(
                line,
                format!("unsupported shared type `{elem_type}`"),
            ));
        }
        let name = self.expect_ident("shared symbol name")?;
        let count = if !self.eat(&TokKind::LBracket) {
            Some(1)
        } else if self.eat(&TokKind::RBracket) {
            None
        } else {
            let count = self.expect_u32("shared array length");
            if !self.eat(&TokKind::RBracket) {
                self.errors.push(ParseError {
                    line: self.cur_line(),
                    message: "expected `]` after shared array length".to_string(),
                });
            }
            count
        };
        if !self.eat(&TokKind::Semicolon) {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: "expected `;` after `.shared` declaration".to_string(),
            });
        }
        Some(PtxSmemDecl {
            is_extern,
            // PTX defaults to natural element alignment, not a fixed slab alignment.
            align: align.or_else(|| ptx_type_bytes(&elem_type)).unwrap_or(1),
            elem_type,
            name,
            count,
        })
    }

    fn parse_data_decl(&mut self, space: DataSpace) -> Option<PtxDataDecl> {
        let line = self.cur_line();
        let _kw = self.expect_ident(".const or .global")?;
        let mut align: u32 = 4;
        let mut elem_type = String::new();
        while let Some(Tok {
            kind: TokKind::Ident(s),
            ..
        }) = self.peek().cloned()
        {
            if s == ".align" {
                self.pos += 1;
                if let Some(a) = self.expect_u32("data .align") {
                    align = a;
                }
            } else if s.starts_with('.') {
                self.pos += 1;
                append_type_word(&mut elem_type, &s);
            } else {
                break;
            }
        }
        let Some(eb @ (1 | 2 | 4 | 8)) = ptx_type_bytes(&elem_type) else {
            self.errors.push(ParseError::new(
                line,
                format!("unsupported static data type `{elem_type}`"),
            ));
            return None;
        };
        let name = self.expect_ident("data symbol name")?;
        let mut count = None;
        if self.eat(&TokKind::LBracket) && !self.eat(&TokKind::RBracket) {
            count = self.expect_u32("data array length");
            if !self.eat(&TokKind::RBracket) {
                self.errors.push(ParseError {
                    line: self.cur_line(),
                    message: "expected `]` after data array length".to_string(),
                });
            }
        }
        let init_bytes = if self.eat(&TokKind::Equals) {
            let mut bytes = Vec::new();
            if self.eat(&TokKind::LBrace) {
                while !self.eat(&TokKind::RBrace) {
                    if self.peek().is_none() {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: "unterminated data initializer `{`".to_string(),
                        });
                        break;
                    }
                    if let Some(val) = self.parse_init_elem_bits(eb) {
                        bytes.extend_from_slice(&val);
                    } else {
                        self.sync_to_semicolon();
                        return None;
                    }
                    let _ = self.eat(&TokKind::Comma);
                }
            } else if let Some(val) = self.parse_init_elem_bits(eb) {
                bytes.extend_from_slice(&val);
            } else {
                self.sync_to_semicolon();
                return None;
            }
            Some(bytes)
        } else {
            None
        };
        if !self.eat(&TokKind::Semicolon) {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: "expected `;` after data declaration".to_string(),
            });
            self.sync_to_semicolon();
        }
        Some(PtxDataDecl {
            line,
            space,
            align,
            elem_type,
            name,
            count,
            init_bytes,
        })
    }

    fn parse_init_elem_bits(&mut self, elem_bytes: u32) -> Option<Vec<u8>> {
        let line = self.cur_line();
        let neg = self.eat(&TokKind::Minus);
        let s = self.expect_ident("data initializer value")?;
        let bits = match self.parse_literal(&s, neg, line)? {
            Operand::ImmInt(v) => v as u64,
            Operand::ImmF32Bits(v) if elem_bytes == 4 => u64::from(v),
            Operand::ImmF64Bits(v) if elem_bytes == 8 => v,
            _ => {
                self.errors.push(ParseError::new(
                    line,
                    format!("initializer `{s}` does not fit {elem_bytes}-byte elements"),
                ));
                return None;
            }
        };
        Some(bits.to_le_bytes()[..elem_bytes as usize].to_vec())
    }

    fn parse_literal(&mut self, s: &str, neg: bool, line: u32) -> Option<Operand> {
        let literal = if !neg && s.len() == 10 && (s.starts_with("0f") || s.starts_with("0F")) {
            u32::from_str_radix(&s[2..], 16)
                .ok()
                .map(Operand::ImmF32Bits)
        } else if !neg && s.len() == 18 && (s.starts_with("0d") || s.starts_with("0D")) {
            u64::from_str_radix(&s[2..], 16)
                .ok()
                .map(Operand::ImmF64Bits)
        } else {
            parse_i64_literal(s).map(|v| Operand::ImmInt(if neg { v.wrapping_neg() } else { v }))
        };
        if literal.is_none() {
            let sign = if neg { "-" } else { "" };
            self.errors.push(ParseError::new(
                line,
                format!("unsupported numeric literal `{sign}{s}`"),
            ));
        }
        literal
    }

    fn parse_param_decl_core(&mut self, allow_reg: bool) -> Option<PtxParam> {
        let p_kw = self.expect_ident(if allow_reg {
            ".param or .reg"
        } else {
            ".param"
        })?;
        let is_reg = match p_kw.as_str() {
            ".param" => false,
            ".reg" if allow_reg => true,
            _ => {
                self.errors.push(ParseError {
                    line: self.cur_line(),
                    message: format!("expected `.param`, got `{p_kw}`"),
                });
                return None;
            }
        };
        let mut align = None;
        let mut dtype = String::new();
        while let Some(Tok {
            kind: TokKind::Ident(s),
            ..
        }) = self.peek().cloned()
        {
            if s == ".align" {
                self.pos += 1;
                align = self.expect_u32(".param .align");
            } else if s.starts_with('.') {
                self.pos += 1;
                append_type_word(&mut dtype, &s);
            } else {
                break;
            }
        }
        if !is_ptx_storage_dtype(&dtype) {
            self.errors.push(ParseError::new(
                self.cur_line(),
                format!("unsupported parameter type `{dtype}`"),
            ));
        }
        let name = self.expect_ident("parameter name")?;
        let mut array_len = None;
        if self.eat(&TokKind::LBracket) {
            array_len = self.expect_u32("param array length");
            if !self.eat(&TokKind::RBracket) {
                self.errors.push(ParseError::new(
                    self.cur_line(),
                    "expected `]` after parameter array length",
                ));
            }
        }
        Some(PtxParam {
            is_reg,
            dtype,
            name,
            align,
            array_len,
        })
    }

    fn parse_func(&mut self, is_extern: bool) -> Option<PtxFunc> {
        let line = self.cur_line();
        let kw = self.expect_ident(".func")?;
        if kw != ".func" {
            self.errors.push(ParseError {
                line,
                message: format!("expected `.func`, got `{kw}`"),
            });
            return None;
        }
        let mut ret_params = Vec::new();
        if self.eat(&TokKind::LParen) {
            while !self.eat(&TokKind::RParen) {
                let Some(rp) = self.parse_param_decl_core(true) else {
                    break;
                };
                ret_params.push(rp);
                let _ = self.eat(&TokKind::Comma);
            }
        }
        let name = self.expect_ident("function name")?;
        let mut params = Vec::new();
        if self.eat(&TokKind::LParen) {
            while !self.eat(&TokKind::RParen) {
                let Some(p) = self.parse_param_decl_core(true) else {
                    break;
                };
                params.push(p);
                let _ = self.eat(&TokKind::Comma);
            }
        }
        let body = if self.eat(&TokKind::Semicolon) {
            None
        } else if self.eat(&TokKind::LBrace) {
            Some(self.parse_scope_block(self.cur_line()))
        } else {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: format!("expected `{{` or `;` after `.func {name}` signature"),
            });
            None
        };
        Some(PtxFunc {
            line,
            is_extern,
            ret_params,
            name,
            params,
            body,
        })
    }

    fn parse_entry(&mut self) -> Option<PtxEntry> {
        let line = self.cur_line();
        let kw = self.expect_ident(".entry")?;
        if kw != ".entry" {
            self.errors.push(ParseError {
                line,
                message: format!("expected `.entry`, got `{kw}`"),
            });
            return None;
        }
        let name = self.expect_ident("entry name")?;
        let mut params = Vec::new();
        if !self.eat(&TokKind::LParen) {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: "expected `(` after entry name".to_string(),
            });
            return None;
        }
        while !self.eat(&TokKind::RParen) {
            if !params.is_empty() && !self.eat(&TokKind::Comma) {
                self.errors.push(ParseError::new(
                    self.cur_line(),
                    "expected `,` between entry parameters",
                ));
            }
            params.push(self.parse_param_decl_core(false)?);
        }

        let mut maxntid = None;
        let mut reqntid = None;
        let mut minnctapersm = None;
        let mut maxnreg = None;
        while let Some(Tok {
            kind: TokKind::Ident(s),
            ..
        }) = self.peek().cloned()
        {
            if s == ".maxntid" || s == ".reqntid" {
                if maxntid.is_some() || reqntid.is_some() {
                    self.errors.push(ParseError::new(
                        self.cur_line(),
                        "multiple PTX block-size directives",
                    ));
                }
                self.pos += 1;
                let x = self.expect_u32("ntid.x").unwrap_or(1);
                let y = if self.eat(&TokKind::Comma) {
                    self.expect_u32("ntid.y").unwrap_or(1)
                } else {
                    1
                };
                let z = if self.eat(&TokKind::Comma) {
                    self.expect_u32("ntid.z").unwrap_or(1)
                } else {
                    1
                };
                if s == ".maxntid" {
                    maxntid = Some([x, y, z]);
                } else {
                    reqntid = Some([x, y, z]);
                }
            } else if s == ".minnctapersm" {
                if minnctapersm.is_some() {
                    self.errors.push(ParseError::new(
                        self.cur_line(),
                        "duplicate `.minnctapersm` directive",
                    ));
                }
                self.pos += 1;
                minnctapersm = self.expect_u32(".minnctapersm");
            } else if s == ".maxnreg" {
                if maxnreg.is_some() {
                    self.errors.push(ParseError::new(
                        self.cur_line(),
                        "duplicate `.maxnreg` directive",
                    ));
                }
                self.pos += 1;
                maxnreg = self.expect_u32(".maxnreg");
            } else if s.starts_with('.') {
                self.errors.push(ParseError::new(
                    self.cur_line(),
                    format!("unsupported entry directive `{s}`"),
                ));
                self.pos += 1;
            } else {
                break;
            }
        }

        if !self.eat(&TokKind::LBrace) {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: format!("expected `{{` to start body of `{name}`"),
            });
            return None;
        }

        let body = self.parse_scope_block(self.cur_line());

        Some(PtxEntry {
            name,
            params,
            maxntid,
            reqntid,
            minnctapersm,
            maxnreg,
            regs: body.regs,
            shared: body.shared,
            local_params: body.local_params,
            stmts: body.stmts,
        })
    }

    fn parse_scope_block(&mut self, block_line: u32) -> PtxScopeBlock {
        let mut regs = Vec::new();
        let mut shared = Vec::new();
        let mut local_params = Vec::new();
        let mut stmts = Vec::new();
        while let Some(tok) = self.peek().cloned() {
            match tok.kind {
                TokKind::RBrace => {
                    self.pos += 1;
                    return PtxScopeBlock {
                        line: block_line,
                        regs,
                        shared,
                        local_params,
                        stmts,
                    };
                }
                TokKind::LBrace => {
                    let inner_line = tok.line;
                    self.pos += 1;
                    let inner = self.parse_scope_block(inner_line);
                    stmts.push(PtxStmt::Scope(inner));
                }
                TokKind::Ident(ref s) if s == ".reg" => {
                    self.pos += 1;
                    self.parse_reg_decl(&mut regs);
                }
                TokKind::Ident(ref s) if s == ".extern" => {
                    self.pos += 1;
                    if let Some(sm) = self.parse_smem_decl(true) {
                        shared.push(sm);
                    }
                }
                TokKind::Ident(ref s) if s == ".shared" => {
                    if let Some(sm) = self.parse_smem_decl(false) {
                        shared.push(sm);
                    }
                }
                TokKind::Ident(ref s) if s == ".param" => {
                    if let Some(p) = self.parse_param_decl_core(false) {
                        local_params.push(p);
                    }
                    if !self.eat(&TokKind::Semicolon) {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: "expected `;` after local `.param` declaration".to_string(),
                        });
                        self.sync_to_semicolon();
                    }
                }
                TokKind::Ident(ref s) if s.starts_with('.') => {
                    self.errors.push(ParseError::new(
                        tok.line,
                        format!("unsupported body directive `{s}`"),
                    ));
                    self.pos += 1;
                }
                TokKind::Ident(ref label_name)
                    if self
                        .peek_offset(1)
                        .is_some_and(|t| t.kind == TokKind::Colon) =>
                {
                    let name = label_name.clone();
                    let line = tok.line;
                    self.pos += 2;
                    stmts.push(PtxStmt::Label { line, name });
                }
                _ => {
                    if let Some(inst) = self.parse_inst() {
                        stmts.push(PtxStmt::Inst(inst));
                    }
                }
            }
        }
        self.errors.push(ParseError {
            line: self.cur_line(),
            message: "unterminated `{` block in PTX entry".to_string(),
        });
        PtxScopeBlock {
            line: block_line,
            regs,
            shared,
            local_params,
            stmts,
        }
    }

    fn parse_reg_decl(&mut self, regs: &mut Vec<PtxRegDecl>) {
        let mut dtype = String::new();
        while let Some(Tok {
            kind: TokKind::Ident(s),
            ..
        }) = self.peek().cloned()
        {
            if s.starts_with('.') {
                self.pos += 1;
                append_type_word(&mut dtype, &s);
            } else {
                break;
            }
        }
        if !is_ptx_storage_dtype(&dtype) {
            self.errors.push(ParseError::new(
                self.cur_line(),
                format!("unsupported register type `{dtype}`"),
            ));
        }
        loop {
            let Some(prefix) = self.expect_ident("register name") else {
                self.sync_to_semicolon();
                return;
            };
            let count = if self.eat(&TokKind::LAngle) {
                let c = self.expect_u32("register count");
                if !self.eat(&TokKind::RAngle) {
                    self.errors.push(ParseError::new(
                        self.cur_line(),
                        "expected `>` after register count",
                    ));
                }
                c
            } else {
                None
            };
            regs.push(PtxRegDecl {
                dtype: dtype.clone(),
                prefix,
                count,
            });
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        if !self.eat(&TokKind::Semicolon) {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: "expected `;` after `.reg` declaration".to_string(),
            });
            self.sync_to_semicolon();
        }
    }

    fn parse_inst(&mut self) -> Option<PtxInst> {
        let line = self.cur_line();
        let guard = if self.eat(&TokKind::At) {
            let negated = self.eat(&TokKind::Bang);
            let pred_reg = self.expect_ident("guard predicate register")?;
            Some(PredGuard { negated, pred_reg })
        } else {
            None
        };

        let full = self.expect_ident("instruction mnemonic")?;
        let mut parts = full.split('.');
        let opcode = parts.next().unwrap_or_default().to_string();
        let modifiers: Vec<String> = parts.map(ToString::to_string).collect();

        let mut operands = Vec::new();
        if !self.eat(&TokKind::Semicolon) {
            loop {
                if let Some(op) = self.parse_operand() {
                    operands.push(op);
                } else {
                    self.sync_to_semicolon();
                    return None;
                }
                if self.eat(&TokKind::Comma) {
                    continue;
                }
                if self.eat(&TokKind::Semicolon) {
                    break;
                }
                self.errors.push(ParseError {
                    line: self.cur_line(),
                    message: format!("expected `,` or `;` after operand in `{full}`"),
                });
                self.sync_to_semicolon();
                return None;
            }
        }

        Some(PtxInst {
            line,
            guard,
            opcode,
            modifiers,
            operands,
        })
    }

    fn parse_operand(&mut self) -> Option<Operand> {
        let Some(tok) = self.peek().cloned() else {
            self.errors.push(ParseError::new(
                self.cur_line(),
                "expected operand at end of input",
            ));
            return None;
        };
        match tok.kind {
            TokKind::LBrace => {
                self.pos += 1;
                let mut items = Vec::new();
                while !self.eat(&TokKind::RBrace) {
                    items.push(self.parse_operand()?);
                    let _ = self.eat(&TokKind::Comma);
                }
                Some(Operand::Tuple(items))
            }
            TokKind::LParen => {
                self.pos += 1;
                let mut items = Vec::new();
                while !self.eat(&TokKind::RParen) {
                    items.push(self.parse_operand()?);
                    let _ = self.eat(&TokKind::Comma);
                }
                Some(Operand::Tuple(items))
            }
            TokKind::LBracket => {
                self.pos += 1;
                let base = self.expect_ident("memory base")?;
                if self.eat(&TokKind::Comma) {
                    // TMA tensor-map coordinate operand: `[tmap_base, {c0, c1, ...}]`.
                    let coord_op = self.parse_operand()?;
                    let coords = match coord_op {
                        Operand::Tuple(items) => items,
                        other => vec![other],
                    };
                    if !self.eat(&TokKind::RBracket) {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: "expected `]` closing tensor coordinate operand".to_string(),
                        });
                        return None;
                    }
                    return Some(Operand::TensorCoord { base, coords });
                }
                let mut offset: i64 = 0;
                if self.eat(&TokKind::Plus) {
                    let neg_after_plus = self.eat(&TokKind::Minus);
                    let s = self.expect_ident("memory offset")?;
                    let Some(v) = parse_i64_literal(&s) else {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: format!("invalid integer memory offset `+{s}`"),
                        });
                        return None;
                    };
                    offset = if neg_after_plus { v.wrapping_neg() } else { v };
                } else if self.eat(&TokKind::Minus) {
                    let s = self.expect_ident("memory offset")?;
                    let Some(v) = parse_i64_literal(&s) else {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: format!("invalid integer memory offset `-{s}`"),
                        });
                        return None;
                    };
                    offset = v.wrapping_neg();
                }
                if !self.eat(&TokKind::RBracket) {
                    self.errors.push(ParseError {
                        line: self.cur_line(),
                        message: "expected `]` closing memory operand".to_string(),
                    });
                    return None;
                }
                Some(Operand::Mem { base, offset })
            }
            TokKind::Minus => {
                self.pos += 1;
                let s = self.expect_ident("negative literal")?;
                self.parse_literal(&s, true, tok.line)
            }
            TokKind::Ident(s) => {
                self.pos += 1;
                if s.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
                    self.parse_literal(&s, false, tok.line)
                } else if self.eat(&TokKind::Pipe) {
                    let second = self.expect_ident("second register in dual operand")?;
                    Some(Operand::DualReg(s, second))
                } else if s == "_" {
                    Some(Operand::Discard)
                } else if s.starts_with('%') {
                    Some(Operand::Reg(s))
                } else {
                    Some(Operand::Ident(s))
                }
            }
            _ => {
                self.errors.push(ParseError {
                    line: tok.line,
                    message: format!("unexpected token `{:?}` in operand", tok.kind),
                });
                None
            }
        }
    }
}

// PTX uses C-style octal and hexadecimal plus binary and an optional unsigned suffix.
fn parse_i64_literal(s: &str) -> Option<i64> {
    let s = s.strip_suffix(['u', 'U']).unwrap_or(s);
    let (digits, radix) = match s.as_bytes() {
        [b'0', b'x' | b'X', ..] => (&s[2..], 16),
        [b'0', b'b' | b'B', ..] => (&s[2..], 2),
        [b'0', ..] => (s, 8),
        _ => (s, 10),
    };
    u64::from_str_radix(digits, radix).ok().map(|v| v as i64)
}

/// Parse the simulator subset, not a general assembler grammar. Hopper accepts
/// PTX 8.0–8.7 or 9.0 and Blackwell accepts 8.7 or 9.0. Addresses are 64-bit.
/// Debug directives, target qualifiers, cluster directives and decimal floating
/// literals are unsupported. Supply concrete cluster geometry via `SimConfig`.
pub fn parse_ptx(src: &str) -> Result<PtxModule, Vec<ParseError>> {
    let toks = tokenize(src)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        errors: Vec::new(),
    };
    let module = parser.parse_module();
    if parser.errors.is_empty() {
        Ok(module)
    } else {
        Err(parser.errors)
    }
}
