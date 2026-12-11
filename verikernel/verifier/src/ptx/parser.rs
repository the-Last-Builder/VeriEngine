//! Deterministic, collect-all-errors parser for canonical `sm_120`/`sm_120a` PTX.

use super::ast::{
    Operand, PredGuard, PtxEntry, PtxInst, PtxModule, PtxParam, PtxRegDecl, PtxSmemDecl, PtxStmt,
    PtxTarget,
};
use std::fmt;

/// Structured PTX parse error with 1-based line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: u32,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ptx:{}: {}", self.line, self.message)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TokKind {
    Ident(String),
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
        match self.peek().cloned() {
            Some(Tok {
                kind: TokKind::Ident(s),
                ..
            }) => {
                self.pos += 1;
                Some(s)
            }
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
        let s = self.expect_ident(ctx)?;
        match parse_i64_literal(&s) {
            Some(v) if v >= 0 && v <= i64::from(u32::MAX) => Some(v as u32),
            _ => {
                self.errors.push(ParseError {
                    line: self.cur_line(),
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
        let mut address_size: u32 = 0;
        let mut extern_shared = Vec::new();
        let mut entries = Vec::new();

        while let Some(tok) = self.peek().cloned() {
            match &tok.kind {
                TokKind::Ident(word) if word == ".version" => {
                    self.pos += 1;
                    if let Some(v) = self.expect_ident(".version value") {
                        version = v;
                    }
                }
                TokKind::Ident(word) if word == ".target" => {
                    self.pos += 1;
                    if let Some(t) = self.expect_ident(".target arch") {
                        target = match t.as_str() {
                            "sm_120" => PtxTarget::Sm120,
                            "sm_120a" => PtxTarget::Sm120a,
                            _ => PtxTarget::Other(t),
                        };
                    }
                }
                TokKind::Ident(word) if word == ".address_size" => {
                    self.pos += 1;
                    if let Some(sz) = self.expect_u32(".address_size") {
                        address_size = sz;
                    }
                }
                TokKind::Ident(word) if word == ".extern" => {
                    self.pos += 1;
                    if let Some(sm) = self.parse_smem_decl(true) {
                        extern_shared.push(sm);
                    }
                }
                TokKind::Ident(word) if word == ".shared" => {
                    if let Some(sm) = self.parse_smem_decl(false) {
                        extern_shared.push(sm);
                    }
                }
                TokKind::Ident(word) if word == ".visible" || word == ".entry" => {
                    if word == ".visible" {
                        self.pos += 1;
                    }
                    if let Some(entry) = self.parse_entry() {
                        entries.push(entry);
                    }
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
        if matches!(&target, PtxTarget::Other(s) if s.is_empty()) {
            self.errors.push(ParseError {
                line: 1,
                message: "missing `.target` directive".to_string(),
            });
        }
        if address_size != 64 {
            self.errors.push(ParseError {
                line: 1,
                message: format!(
                    "canonical sm_120 PTX requires `.address_size 64`, got {address_size}"
                ),
            });
        }

        PtxModule {
            version,
            target,
            address_size,
            extern_shared,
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
        let mut align: u32 = 16;
        let mut elem_type = "b8".to_string();
        loop {
            match self.peek().cloned() {
                Some(Tok {
                    kind: TokKind::Ident(s),
                    ..
                }) if s == ".align" => {
                    self.pos += 1;
                    if let Some(a) = self.expect_u32(".align value") {
                        align = a;
                    }
                }
                Some(Tok {
                    kind: TokKind::Ident(s),
                    ..
                }) if s.starts_with('.') => {
                    self.pos += 1;
                    elem_type = s.trim_start_matches('.').to_string();
                }
                _ => break,
            }
        }
        let name = self.expect_ident("shared symbol name")?;
        let mut count = None;
        if self.eat(&TokKind::LBracket) && !self.eat(&TokKind::RBracket) {
            count = self.expect_u32("shared array length");
            if !self.eat(&TokKind::RBracket) {
                self.errors.push(ParseError {
                    line: self.cur_line(),
                    message: "expected `]` after shared array length".to_string(),
                });
            }
        }
        if !self.eat(&TokKind::Semicolon) {
            self.errors.push(ParseError {
                line: self.cur_line(),
                message: "expected `;` after `.shared` declaration".to_string(),
            });
        }
        Some(PtxSmemDecl {
            is_extern,
            align,
            elem_type,
            name,
            count,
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
            let p_kw = self.expect_ident(".param")?;
            if p_kw != ".param" {
                self.errors.push(ParseError {
                    line: self.cur_line(),
                    message: format!("expected `.param`, got `{p_kw}`"),
                });
                break;
            }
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
                    dtype = s.trim_start_matches('.').to_string();
                } else {
                    break;
                }
            }
            let pname = self.expect_ident("parameter name")?;
            let mut array_len = None;
            if self.eat(&TokKind::LBracket) {
                array_len = self.expect_u32("param array length");
                let _ = self.eat(&TokKind::RBracket);
            }
            params.push(PtxParam {
                dtype,
                name: pname,
                align,
                array_len,
            });
            let _ = self.eat(&TokKind::Comma);
        }

        let mut maxntid = None;
        let mut reqntid = None;
        while let Some(Tok {
            kind: TokKind::Ident(s),
            ..
        }) = self.peek().cloned()
        {
            if s == ".maxntid" || s == ".reqntid" {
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
            } else if s == ".minnctapersm" || s == ".maxclusterrank" || s == ".blocksareclusters" {
                self.pos += 1;
                while let Some(Tok {
                    kind: TokKind::Ident(v),
                    ..
                }) = self.peek().cloned()
                {
                    if v.starts_with('.') {
                        break;
                    }
                    self.pos += 1;
                    let _ = self.eat(&TokKind::Comma);
                }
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

        let mut regs = Vec::new();
        let mut shared = Vec::new();
        let mut stmts = Vec::new();
        self.parse_block_body(&mut regs, &mut shared, &mut stmts);

        Some(PtxEntry {
            name,
            params,
            maxntid,
            reqntid,
            regs,
            shared,
            stmts,
        })
    }

    fn parse_block_body(
        &mut self,
        regs: &mut Vec<PtxRegDecl>,
        shared: &mut Vec<PtxSmemDecl>,
        stmts: &mut Vec<PtxStmt>,
    ) {
        while let Some(tok) = self.peek().cloned() {
            match tok.kind {
                TokKind::RBrace => {
                    self.pos += 1;
                    return;
                }
                TokKind::LBrace => {
                    // Flatten inner lexical register scopes (e.g. `{ .reg .pred p; ... }`).
                    self.pos += 1;
                    self.parse_block_body(regs, shared, stmts);
                }
                TokKind::Ident(ref s) if s == ".reg" => {
                    self.pos += 1;
                    self.parse_reg_decl(regs);
                }
                TokKind::Ident(ref s) if s == ".shared" => {
                    if let Some(sm) = self.parse_smem_decl(false) {
                        shared.push(sm);
                    }
                }
                TokKind::Ident(ref s) if s == ".local" => {
                    // Preserve `.local` as a fail-closed pseudo-instruction for `verikernel-core`.
                    self.pos += 1;
                    self.sync_to_semicolon();
                    stmts.push(PtxStmt::Inst(PtxInst {
                        line: tok.line,
                        guard: None,
                        opcode: "alloca".to_string(),
                        modifiers: vec!["local".to_string()],
                        operands: Vec::new(),
                    }));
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
                dtype = s.trim_start_matches('.').to_string();
            } else {
                break;
            }
        }
        loop {
            let Some(prefix) = self.expect_ident("register name") else {
                self.sync_to_semicolon();
                return;
            };
            let count = if self.eat(&TokKind::LAngle) {
                let c = self.expect_u32("register count");
                let _ = self.eat(&TokKind::RAngle);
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
        let tok = self.peek()?.clone();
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
            TokKind::LBracket => {
                self.pos += 1;
                let base = self.expect_ident("memory base")?;
                let mut offset: i64 = 0;
                if self.eat(&TokKind::Plus) {
                    let s = self.expect_ident("memory offset")?;
                    let Some(v) = parse_i64_literal(&s) else {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: format!("invalid integer memory offset `+{s}`"),
                        });
                        return None;
                    };
                    offset = v;
                } else if self.eat(&TokKind::Minus) {
                    let s = self.expect_ident("memory offset")?;
                    let Some(v) = parse_i64_literal(&s) else {
                        self.errors.push(ParseError {
                            line: self.cur_line(),
                            message: format!("invalid integer memory offset `-{s}`"),
                        });
                        return None;
                    };
                    offset = -v;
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
                let v = parse_i64_literal(&s)?;
                Some(Operand::ImmInt(-v))
            }
            TokKind::Ident(s) => {
                self.pos += 1;
                if s == "_" {
                    if self.eat(&TokKind::Pipe) {
                        let second = self.expect_ident("second register in dual operand")?;
                        if !second.starts_with('%') && second != "_" {
                            self.errors.push(ParseError {
                                line: self.cur_line(),
                                message: format!(
                                    "expected register or `_` after `|`, got `{second}`"
                                ),
                            });
                            return None;
                        }
                        Some(Operand::DualReg(s, second))
                    } else {
                        Some(Operand::Discard)
                    }
                } else if let Some(hex) = s.strip_prefix("0f").or_else(|| s.strip_prefix("0F")) {
                    u32::from_str_radix(hex, 16)
                        .ok()
                        .map(Operand::ImmF32Bits)
                        .or_else(|| {
                            self.errors.push(ParseError {
                                line: tok.line,
                                message: format!("invalid f32 hex literal `{s}`"),
                            });
                            None
                        })
                } else if let Some(hex) = s.strip_prefix("0d").or_else(|| s.strip_prefix("0D")) {
                    u64::from_str_radix(hex, 16)
                        .ok()
                        .map(Operand::ImmF64Bits)
                        .or_else(|| {
                            self.errors.push(ParseError {
                                line: tok.line,
                                message: format!("invalid f64 hex literal `{s}`"),
                            });
                            None
                        })
                } else if let Some(v) = parse_i64_literal(&s) {
                    Some(Operand::ImmInt(v))
                } else if s.starts_with('%') {
                    if self.eat(&TokKind::Pipe) {
                        let second = self.expect_ident("second register in dual operand")?;
                        if !second.starts_with('%') && second != "_" {
                            self.errors.push(ParseError {
                                line: self.cur_line(),
                                message: format!(
                                    "expected register or `_` after `|`, got `{second}`"
                                ),
                            });
                            return None;
                        }
                        Some(Operand::DualReg(s, second))
                    } else {
                        Some(Operand::Reg(s))
                    }
                } else {
                    if s == "_" && self.eat(&TokKind::Pipe) {
                        let second = self.expect_ident("second register in dual operand")?;
                        return Some(Operand::DualReg(s, second));
                    }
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

fn parse_i64_literal(s: &str) -> Option<i64> {
    let trimmed = s.trim_end_matches(['u', 'U']);
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok().map(|v| v as i64)
    } else {
        trimmed.parse::<i64>().ok()
    }
}

/// Parses canonical `sm_120`/`sm_120a` PTX source text, collecting all syntax errors in one pass.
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
