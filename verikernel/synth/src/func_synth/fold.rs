//! Recover uniform counted reductions from unrolled PTX. The reference provides
//! only the partition size and binder name. Infer every load stride from two
//! actual leaves, then require a bijection with the entire unrolled subtree.
use super::*;

fn terms(x: &X, op: B) -> usize {
    match &**x {
        Node::Binary(b, a, c) if *b == op => terms(a, op) + terms(c, op),
        _ => 1,
    }
}
fn partition<'a>(x: &'a X, op: B, local: usize, out: &mut Vec<&'a X>) {
    if let Node::Binary(b, a, c) = &**x
        && *b == op
        && (local == 1 || terms(x, op) > local)
    {
        partition(a, op, local, out);
        partition(c, op, local, out);
    } else {
        out.push(x);
    }
}
fn loads(x: &X, offsets: &mut Vec<i64>) {
    match &**x {
        Node::Idx(i) => {
            if let Some(Term::Load(_, p)) = i.single() {
                offsets.push(p.offset());
            }
        }
        Node::Unary(_, v) => loads(v, offsets),
        Node::Binary(_, a, b) => {
            loads(a, offsets);
            loads(b, offsets);
        }
        _ => (),
    }
}
// Use the same deterministic order on each side of a multi-vector
// reduction. PTX accumulates across vectors, while tensor slices often
// add adjacent components first. Keep all leaves, including duplicates.
pub(super) fn local_fold(x: &X, op: B) -> X {
    if !(8..=256).contains(&terms(x, op)) {
        return x.clone();
    }
    let mut leaves = vec![];
    partition(x, op, 1, &mut leaves);
    leaves.sort_by_cached_key(|v| {
        let mut offsets = vec![];
        loads(v, &mut offsets);
        offsets
    });
    leaves
        .into_iter()
        .cloned()
        .reduce(|a, b| bin(op, a, b))
        .unwrap_or_else(|| x.clone())
}
fn interpolate(x: &X, y: &X, k: &Index) -> Option<X> {
    if x == y {
        return Some(x.clone());
    }
    match (&**x, &**y) {
        (Node::Idx(a), Node::Idx(b)) => {
            let (Some(Term::Load(i, s)), Some(Term::Load(j, t))) = (a.single(), b.single()) else {
                return None;
            };
            if i != j {
                return None;
            }
            let stride = t.add(&s.scale(-1).ok()?).ok()?.constant()?;
            Some(idx(Index::load(*i, s.add(&k.scale(stride).ok()?).ok()?)))
        }
        (Node::Unary(u, a), Node::Unary(v, b)) if u == v => Some(un(*u, interpolate(a, b, k)?)),
        (Node::Binary(u, a, b), Node::Binary(v, c, d)) if u == v => {
            Some(bin(*u, interpolate(a, c, k)?, interpolate(b, d, k)?))
        }
        _ => None,
    }
}
fn uniform(x: &X, op: B, id: u32, n: i64, body: &X) -> Option<X> {
    let mut lanes = vec![];
    partition(x, op, terms(body, op), &mut lanes);
    if lanes.len() as i64 != n || n < 2 {
        return None;
    }
    lanes.sort_by_cached_key(|v| {
        let mut offsets = vec![];
        loads(v, &mut offsets);
        offsets
    });
    let term = interpolate(lanes[0], lanes[1], &Index::var(id, n))?;
    for (k, lane) in lanes.into_iter().enumerate() {
        if &term.bind(id, &Index::num(k as i64)).ok()? != lane {
            return None;
        }
    }
    Some(Rc::new(Node::Reduce(
        op,
        id,
        n,
        local_fold(&compact(&term, body), op),
    )))
}

pub(super) fn flat_reduction(x: &X, op: B, id: u32) -> Option<X> {
    uniform(x, op, id, terms(x, op) as i64, &lit(0.0))
}

pub(super) fn compact(x: &X, target: &X) -> X {
    match (&**x, &**target) {
        (Node::Binary(..), Node::Reduce(op, id, n, body)) if *n > 32 || terms(body, *op) > 1 => {
            uniform(x, *op, *id, *n, body).unwrap_or_else(|| x.clone())
        }
        (Node::Unary(u, a), Node::Unary(v, b)) if u == v => un(*u, compact(a, b)),
        (Node::Binary(u, a, b), Node::Binary(v, c, d)) if u == v => {
            if matches!(u, B::Mul | B::Add) && (a == d || b == c) {
                bin(*u, compact(b, c), compact(a, d))
            } else {
                bin(*u, compact(a, c), compact(b, d))
            }
        }
        (Node::Select(g, a, b), Node::Select(_, c, d)) => {
            select(g.clone(), compact(a, c), compact(b, d))
        }
        _ => x.clone(),
    }
}
