//! Lexical scopes exist only while constructing the canonical expression table.
use super::{Error, Expr, Module, RefCell, Result, ValueId};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Bindings {
    frames: Vec<Frame>,
    rewritten: BTreeMap<(u32, Lift), ValueId>,
}

struct Frame {
    // Each binder appends its own index node. Ordinals are never recycled,
    // even when the author catches a panic and starts another binder.
    index: u32,
    width: u32,
}

struct Pop<'a>(&'a RefCell<Bindings>);

impl Drop for Pop<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().frames.pop();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Lift {
    /// Locals introduced *inside* the producer are not free to shift.
    cutoff: u32,
    shift: u32,
}

impl Module<'_> {
    pub(crate) fn owner(self) -> Option<u32> {
        self.bindings.borrow().frames.last().map(|f| f.index)
    }

    pub(crate) fn bind(
        self,
        width: u32,
        body: impl FnOnce(ValueId) -> Result<ValueId>,
    ) -> Result<ValueId> {
        let index = self.push(Expr::Local { depth: 0 })?;
        self.bindings.borrow_mut().frames.push(Frame {
            index: index.node,
            width,
        });
        let _pop = Pop(self.bindings);
        body(index)
    }

    pub(crate) fn shift(self, owner: Option<u32>) -> Result<u32> {
        // Values made at module scope cannot contain free locals.
        let Some(index) = owner else { return Ok(0) };
        let mut shift = 0u32;
        for frame in self.bindings.borrow().frames.iter().rev() {
            if frame.index == index {
                return Ok(shift);
            }
            shift = shift.checked_add(frame.width).ok_or(Error::Capacity)?;
        }
        Err(Error::InvalidBinding)
    }

    // Only captures cross a lexical boundary. Reindexing references its
    // producer directly and never rebuilds a coordinate-dependent DAG.
    pub(crate) fn lift(self, id: ValueId, shift: u32) -> Result<ValueId> {
        if shift == 0 {
            return Ok(id);
        }
        let root = (id.node, Lift { cutoff: 0, shift });
        let cache = &mut self.bindings.borrow_mut().rewritten;
        if let Some(&result) = cache.get(&root) {
            return Ok(result);
        }
        // Postorder over reachable edges only; a long chain of Rust operations
        // must not become a correspondingly deep call stack.
        let mut pending = vec![root];
        while let Some(&(node, sub)) = pending.last() {
            if cache.contains_key(&(node, sub)) {
                pending.pop();
                continue;
            }
            let before = self.data.borrow().math.nodes[node as usize];
            let mut expr = before;
            let count = pending.len();
            let mut visit = |id: &mut ValueId, change: Lift| {
                let key = (id.node, change);
                if let Some(&mapped) = cache.get(&key) {
                    *id = mapped;
                } else {
                    pending.push(key);
                }
            };
            let mut edge = |arg: &mut ValueId, bound: u32| -> Result<()> {
                let cutoff = sub.cutoff.checked_add(bound).ok_or(Error::Capacity)?;
                visit(arg, Lift { cutoff, ..sub });
                Ok(())
            };
            match &mut expr {
                Expr::At { value, index, .. } => {
                    edge(value, 0)?;
                    edge(index, 0)?;
                }
                Expr::Local { depth } => {
                    if *depth >= sub.cutoff {
                        *depth = depth.checked_add(sub.shift).ok_or(Error::Capacity)?;
                    }
                }
                Expr::Read { index, .. } => edge(index, 0)?,
                Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
                    edge(arg, 0)?;
                }
                Expr::Decode { bits, .. } => edge(bits, 0)?,
                Expr::Binary { lhs, rhs, .. } => {
                    edge(lhs, 0)?;
                    edge(rhs, 0)?;
                }
                Expr::If {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    edge(cond, 0)?;
                    edge(then_expr, 0)?;
                    edge(else_expr, 0)?;
                }
                Expr::Let { value, body } => {
                    edge(value, 0)?;
                    edge(body, 1)?;
                }
                Expr::Reduce { lo, hi, body, .. } => {
                    edge(lo, 0)?;
                    edge(hi, 0)?;
                    edge(body, 1)?;
                }
                Expr::Fold { init, lo, hi, step } => {
                    edge(init, 0)?;
                    edge(lo, 0)?;
                    edge(hi, 0)?;
                    edge(step, 2)?;
                }
                Expr::Coord { .. }
                | Expr::BoolLit { .. }
                | Expr::IntLit { .. }
                | Expr::RealLit { .. }
                | Expr::Dim { .. }
                | Expr::Scalar { .. }
                | Expr::Length { .. } => {}
            }
            if count == pending.len() {
                let mapped = if expr == before {
                    ValueId { node, output: 0 }
                } else {
                    self.push(expr)?
                };
                cache.insert((node, sub), mapped);
                pending.pop();
            }
        }
        Ok(cache[&root])
    }
}
