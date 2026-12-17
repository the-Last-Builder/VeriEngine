//! Optional, untrusted candidates captured at DSL expansion boundaries.

use super::{KernelBuilder, Pred, Reg32, Reg64};
use std::collections::BTreeSet;
use std::fmt::{self, Write as _};
use std::ops::Range;
use std::sync::Arc;

const MAX_RECORDS: usize = 16_384;
const MAX_BYTES: usize = 1 << 20;

#[derive(Clone, Debug)]
pub(super) struct Record {
    rows: Range<usize>,
    expansion: Expansion,
}

#[derive(Clone, Debug)]
pub(super) enum Expansion {
    GlobalIndex1d {
        cta: Reg32,
        tid: Reg32,
        block_x: u32,
        index: Reg32,
    },
    GlobalAddr1d {
        base: Reg64,
        idx: Reg32,
        elem_bytes: u32,
        off: Reg64,
        addr: Reg64,
    },
    IfThen {
        cond: Pred,
        body: Range<usize>,
    },
    IfElse {
        cond: Pred,
        then_body: Range<usize>,
        else_body: Range<usize>,
    },
    WhileLtU32Step {
        iv: Reg32,
        bound: Reg32,
        step: u32,
        p_loop: Pred,
        body: Range<usize>,
    },
}

fn simple_symbol(name: &str) -> bool {
    !name.is_empty()
        && name != "_"
        && !name.starts_with("L_")
        && name
            .bytes()
            .enumerate()
            .all(|(i, c)| c.is_ascii_alphabetic() || c == b'_' || (i > 0 && c.is_ascii_digit()))
}

impl KernelBuilder {
    // A shared handle can come from a different builder, bypassing local declarations.
    pub(crate) fn note_shared_symbol(&mut self, name: &str) {
        if !simple_symbol(name) {
            self.expansions = None;
        }
    }

    pub(super) fn emit_body(&mut self, body: impl FnOnce(&mut Self)) -> Range<usize> {
        let start = self.body.len();
        // A closure can replace the builder with a clone from another callback at the same row.
        let marker = Arc::new(());
        let outer = self.open_body.replace(Arc::clone(&marker));
        body(self);
        if !matches!(&self.open_body, Some(current) if Arc::ptr_eq(current, &marker)) {
            self.replaced_body = true;
            self.expansions = None;
        }
        self.open_body = outer;
        start..self.body.len()
    }

    pub(super) fn record(&mut self, start: usize, expansion: Expansion) {
        if let Some(records) = &mut self.expansions {
            if records.len() == MAX_RECORDS {
                self.expansions = None;
            } else {
                records.push(Record {
                    rows: start..self.body.len(),
                    expansion,
                });
            }
        }
    }

    pub(super) fn hints_json(&mut self) -> Option<String> {
        let mut records = self.expansions.take()?;
        // Every recorded boundary is a prefix length of this body.
        u32::try_from(self.body.len()).ok()?;
        if records.is_empty()
            || self.open_body.is_some()
            || self
                .body
                .iter()
                .any(|row| matches!(row, super::Row::Text(text) if text.contains(['\r', '\n'])))
        {
            return None;
        }
        let mut seen = BTreeSet::new();
        let names = std::iter::once(self.entry.as_str())
            .chain(self.params.iter().map(|(_, name)| name.as_str()))
            .chain(self.shared.iter().map(|region| region.name()));
        for name in names {
            if !simple_symbol(name) || !seen.insert(name) {
                return None;
            }
        }
        encode(&mut records)
    }
}

impl Record {
    fn key(&self) -> &'static str {
        match self.expansion {
            Expansion::GlobalIndex1d { .. } => "global_index_1d",
            Expansion::GlobalAddr1d { .. } => "global_addr_1d",
            Expansion::IfThen { .. } => "if_then",
            Expansion::IfElse { .. } => "if_else",
            Expansion::WhileLtU32Step { .. } => "while_lt_u32_step",
        }
    }

    fn write_array(&self, out: &mut String) -> fmt::Result {
        let start = self.rows.start;
        let end = self.rows.end;
        match &self.expansion {
            Expansion::GlobalIndex1d {
                cta,
                tid,
                block_x,
                index,
            } => {
                write!(out, "[{start},{},{},{block_x},{}]", cta.0, tid.0, index.0)
            }
            Expansion::GlobalAddr1d {
                base,
                idx,
                elem_bytes,
                off,
                addr,
            } => {
                write!(
                    out,
                    "[{start},{},{},{elem_bytes},{},{}]",
                    base.0, idx.0, off.0, addr.0
                )
            }
            Expansion::IfThen { cond, body } => {
                write!(
                    out,
                    "[{start},{end},{},{},{}]",
                    cond.0, body.start, body.end
                )
            }
            Expansion::IfElse {
                cond,
                then_body,
                else_body,
            } => {
                write!(
                    out,
                    "[{start},{end},{},{},{},{},{}]",
                    cond.0, then_body.start, then_body.end, else_body.start, else_body.end
                )
            }
            Expansion::WhileLtU32Step {
                iv,
                bound,
                step,
                p_loop,
                body,
            } => {
                write!(
                    out,
                    "[{start},{end},{},{},{step},{},{},{}]",
                    iv.0, bound.0, p_loop.0, body.start, body.end
                )
            }
        }
    }
}

fn encode(records: &mut [Record]) -> Option<String> {
    // Nested calls finish inside out. Group by operation, then restore static row order.
    records.sort_unstable_by_key(|r| (r.key(), r.rows.start));
    let mut out = String::from("{");
    let mut chunk = String::new();
    let mut previous = None;
    for record in records {
        chunk.clear();
        let key = record.key();
        if previous == Some(key) {
            chunk.push(',');
        } else {
            if previous.is_some() {
                chunk.push_str("],");
            }
            write!(chunk, "\"{key}\":[").ok()?;
            previous = Some(key);
        }
        record.write_array(&mut chunk).ok()?;
        if out.len().checked_add(chunk.len())? > MAX_BYTES - 2 {
            return None;
        }
        out.push_str(&chunk);
    }
    out.push_str("]}");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_byte_limit_is_independent_of_record_count() {
        // Exercise long decimal operands without allocating a billion PTX rows.
        let mut records: Vec<_> = (0..MAX_RECORDS)
            .map(|i| {
                let start = 1_000_000_000 + 6 * i;
                Record {
                    rows: start..start + 6,
                    expansion: Expansion::WhileLtU32Step {
                        iv: Reg32(1_000_000_000),
                        bound: Reg32(1_000_000_001),
                        step: u32::MAX,
                        p_loop: Pred(1_000_000_000),
                        body: start + 3..start + 3,
                    },
                }
            })
            .collect();
        let small = encode(&mut records[..MAX_RECORDS / 2]).expect("below byte limit");
        assert!(small.len() <= MAX_BYTES);
        assert!(encode(&mut records).is_none());
    }

    #[test]
    fn multiline_body_row_suppresses_attribution() {
        let mut kb = KernelBuilder::new("rows");
        let base = kb.param_ptr("base");
        let idx = kb.tid_x();
        kb.emit_ptx("bar.sync 0;\n    bar.sync 0;");
        kb.global_addr_1d(base, idx, 4);
        let (ptx, bytes) = kb.clone().finish();
        assert_eq!(kb.finish_with_hints(), (ptx, bytes, None));
    }
}
