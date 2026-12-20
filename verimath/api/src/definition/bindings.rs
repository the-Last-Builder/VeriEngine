//! Lexical scopes exist only while constructing the canonical expression table.
use super::{Error, Expr, Module, RefCell, Result, ValueId};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Bindings {
    frames: Vec<Frame>,
    /// Minimum length of a local environment needed by each node, computed
    /// on demand in topological order and reused across every lift.
    required: Vec<u32>,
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

// The second argument counts binders introduced on this edge, not at the
// parent as a whole. Bounds and initial values stay in the enclosing scope.
fn edges(expr: &mut Expr, mut edge: impl FnMut(&mut ValueId, u32) -> Result<()>) -> Result<()> {
    match expr {
        Expr::At { value, index, .. } => {
            edge(value, 0)?;
            edge(index, 0)?;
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
        Expr::Local { .. }
        | Expr::Coord { .. }
        | Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Length { .. } => {}
    }
    Ok(())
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

    pub(crate) fn bind_pair(
        self,
        width: u32,
        body: impl FnOnce(ValueId) -> Result<(ValueId, ValueId)>,
    ) -> Result<(ValueId, ValueId)> {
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
        let Bindings {
            required,
            rewritten: cache,
            ..
        } = &mut *self.bindings.borrow_mut();
        while required.len() <= id.node as usize {
            let mut expr = self.data.borrow().math.nodes[required.len()];
            let mut need = match expr {
                Expr::Local { depth } => depth.checked_add(1).ok_or(Error::Capacity)?,
                _ => 0,
            };
            edges(&mut expr, |arg, bound| {
                need = need.max(required[arg.node as usize].saturating_sub(bound));
                Ok(())
            })?;
            required.push(need);
        }
        if required[id.node as usize] == 0 {
            return Ok(id);
        }
        let root = (id.node, Lift { cutoff: 0, shift });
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
            let mut expr = self.data.borrow().math.nodes[node as usize];
            let count = pending.len();
            if let Expr::Local { depth } = &mut expr {
                *depth = depth.checked_add(sub.shift).ok_or(Error::Capacity)?;
            }
            edges(&mut expr, |arg, bound| {
                let cutoff = sub.cutoff.checked_add(bound).ok_or(Error::Capacity)?;
                if required[arg.node as usize] > cutoff {
                    let key = (arg.node, Lift { cutoff, ..sub });
                    if let Some(&mapped) = cache.get(&key) {
                        *arg = mapped;
                    } else {
                        pending.push(key);
                    }
                }
                Ok(())
            })?;
            if count == pending.len() {
                let mapped = self.push(expr)?;
                cache.insert((node, sub), mapped);
                pending.pop();
            }
        }
        Ok(cache[&root])
    }

    /// Replace every free `Expr::Coord { axis }` in `id` (outside nested `Expr::At`
    /// producer bodies, which introduce their own rank-1 coordinate) with `replacement`,
    /// lifting `replacement`'s locals across any intervening binders.
    pub(crate) fn subst_coord(
        self,
        id: ValueId,
        axis: u32,
        replacement: ValueId,
    ) -> Result<ValueId> {
        let mut cache: BTreeMap<(u32, u32), ValueId> = BTreeMap::new();
        let mut pending: Vec<(u32, u32)> = vec![(id.node, 0)];
        while let Some(&(node, depth)) = pending.last() {
            if cache.contains_key(&(node, depth)) {
                pending.pop();
                continue;
            }
            let orig = self.data.borrow().math.nodes[node as usize];
            if orig == (Expr::Coord { axis }) {
                let rep = self.lift(replacement, depth)?;
                cache.insert((node, depth), rep);
                pending.pop();
                continue;
            }
            let mut expr = orig;
            let count = pending.len();
            match &mut expr {
                Expr::At { index, .. } => {
                    let key = (index.node, depth);
                    if let Some(&mapped) = cache.get(&key) {
                        *index = mapped;
                    } else {
                        pending.push(key);
                    }
                }
                _ => {
                    edges(&mut expr, |arg, bound| {
                        let next_depth = depth.checked_add(bound).ok_or(Error::Capacity)?;
                        let key = (arg.node, next_depth);
                        if let Some(&mapped) = cache.get(&key) {
                            *arg = mapped;
                        } else {
                            pending.push(key);
                        }
                        Ok(())
                    })?;
                }
            }
            if count == pending.len() {
                let mapped = if expr == orig {
                    ValueId { node, output: 0 }
                } else {
                    self.push(expr)?
                };
                cache.insert((node, depth), mapped);
                pending.pop();
            }
        }
        Ok(cache[&(id.node, 0)])
    }

    /// Simultaneously replace every free `Expr::Coord { axis }` with `replacements[axis]`
    /// for `axis < replacements.len()` (outside nested `Expr::At` producer bodies),
    /// lifting replacement locals across any intervening binders.
    pub(crate) fn subst_coords(self, id: ValueId, replacements: &[ValueId]) -> Result<ValueId> {
        let mut cache: BTreeMap<(u32, u32), ValueId> = BTreeMap::new();
        let mut pending: Vec<(u32, u32)> = vec![(id.node, 0)];
        while let Some(&(node, depth)) = pending.last() {
            if cache.contains_key(&(node, depth)) {
                pending.pop();
                continue;
            }
            let orig = self.data.borrow().math.nodes[node as usize];
            if let Expr::Coord { axis } = orig
                && (axis as usize) < replacements.len()
            {
                let rep = self.lift(replacements[axis as usize], depth)?;
                cache.insert((node, depth), rep);
                pending.pop();
                continue;
            }
            let mut expr = orig;
            let count = pending.len();
            match &mut expr {
                Expr::At { index, .. } => {
                    let key = (index.node, depth);
                    if let Some(&mapped) = cache.get(&key) {
                        *index = mapped;
                    } else {
                        pending.push(key);
                    }
                }
                _ => {
                    edges(&mut expr, |arg, bound| {
                        let next_depth = depth.checked_add(bound).ok_or(Error::Capacity)?;
                        let key = (arg.node, next_depth);
                        if let Some(&mapped) = cache.get(&key) {
                            *arg = mapped;
                        } else {
                            pending.push(key);
                        }
                        Ok(())
                    })?;
                }
            }
            if count == pending.len() {
                let mapped = if expr == orig {
                    ValueId { node, output: 0 }
                } else {
                    self.push(expr)?
                };
                cache.insert((node, depth), mapped);
                pending.pop();
            }
        }
        Ok(cache[&(id.node, 0)])
    }
}
