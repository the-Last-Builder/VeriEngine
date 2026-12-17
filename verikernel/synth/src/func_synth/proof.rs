//! Construct rewrite candidates. No equation is discharged here; even an apparently
//! identical pair has to pass admissibility and replay in the certified checker.
use super::*;
use verikernel_certified::func_dag::FuncRewriteStep::*;

fn instantiate(e: &E, id: u32, lane: u32) -> Result<E, String> {
    let sub = |x: &E| instantiate(x, id, lane);
    Ok(match e {
        E::Const(r) => E::Const(*r),
        E::Atom(v) if *v == id => int(i64::from(lane)),
        E::Atom(v) => E::Atom(*v),
        E::Unary(op, x) => unary(*op, sub(x)?),
        E::Binary(op, x, y) => binary(*op, sub(x)?, sub(y)?),
        E::Fma(x, y, z) => E::Fma(Box::new(sub(x)?), Box::new(sub(y)?), Box::new(sub(z)?)),
        _ => return Err("ReduceSplit cannot instantiate guards or nested binders".into()),
    })
}

// Use the constant part of the first varying load as a lane-label hint. A bad
// hint cannot prove anything: replay still consumes every label and complete term.
fn offset(e: &E) -> Option<i128> {
    match e {
        E::Const(k) if k.den == 1 => Some(k.num),
        E::Binary(B::Add, x, y) => offset(x)?.checked_add(offset(y)?),
        E::Binary(B::Mul, x, y) => offset(x)?.checked_mul(offset(y)?),
        E::Atom(_) | E::Unary(..) => Some(0),
        _ => None,
    }
}
fn first_load(e: &E) -> Option<(u32, i128)> {
    match e {
        E::Unary(U::Load(i), x) => Some((*i, offset(x)?)),
        E::Unary(_, x) => first_load(x),
        E::Binary(_, x, y) => first_load(x).or_else(|| first_load(y)),
        _ => None,
    }
}
fn terms(e: &E, op: B) -> usize {
    if let E::Binary(k, x, y) = e
        && *k == op
    {
        terms(x, op) + terms(y, op)
    } else {
        1
    }
}
struct Partition<'a> {
    op: B,
    id: u32,
    body: &'a E,
    local: usize,
    origin: Option<(u32, i128, i128)>,
    next: u32,
    n: i64,
}
impl Partition<'_> {
    fn split(&mut self, lhs: &E) -> Result<(E, ReductionTree, FuncProof), String> {
        let op = self.op;
        if let E::Binary(k, l, r) = lhs
            && *k == op
            && terms(lhs, op) > self.local
        {
            let (x, a, pa) = self.split(l)?;
            let (y, b, pb) = self.split(r)?;
            return Ok((
                binary(op, x, y),
                ReductionTree::Join(Box::new(a), Box::new(b)),
                Congruence {
                    op: FuncOp::Binary(op),
                    child_proofs: vec![pa, pb],
                },
            ));
        }
        let label = match (self.origin, first_load(lhs)) {
            (Some((buf, start, step)), Some((i, at))) if i == buf => at
                .checked_sub(start)
                .and_then(|x| x.checked_div(step))
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(self.next),
            _ if self.n == 32 => self.next.reverse_bits() >> 27,
            _ => self.next,
        };
        self.next += 1;
        let mid = instantiate(self.body, self.id, label)?;
        let proof = if self.local >= 8 && op == B::Add {
            let (folded, right) = fold_indices(&mid);
            Trans {
                mid: folded,
                left: Box::new(RatPolyEq),
                right: Box::new(right),
            }
        } else {
            derive(lhs, &mid)?
        };
        Ok((mid, ReductionTree::Lane(label), proof))
    }
}

// Substitution leaves e.g. (row * stride + 7 * 8) + 2 inside a load. Fold
// constant offsets under congruence before normalizing the lane's polynomial.
fn fold_indices(e: &E) -> (E, FuncProof) {
    fn fold(e: &E) -> E {
        let E::Binary(op, x, y) = e else {
            return dup_expr(e);
        };
        let (a, b) = (fold(x), fold(y));
        if let E::Const(k) = b
            && k.den == 1
        {
            if let E::Const(m) = a
                && m.den == 1
            {
                let z = match op {
                    B::Add => k.num.checked_add(m.num),
                    B::Mul => k.num.checked_mul(m.num),
                    _ => None,
                };
                if let Some(num) = z {
                    return E::Const(CoreRat { num, den: 1 });
                }
            }
            if *op == B::Add {
                if k.num == 0 {
                    return a;
                }
                if let E::Binary(B::Add, z, v) = &a
                    && let E::Const(m) = **v
                    && m.den == 1
                    && let Some(num) = k.num.checked_add(m.num)
                {
                    return binary(B::Add, dup_expr(z), E::Const(CoreRat { num, den: 1 }));
                }
            }
        }
        binary(*op, a, b)
    }
    match e {
        E::Unary(op, x) => {
            let (arg, child) = if matches!(op, U::Load(_)) {
                (fold(x), RatPolyEq)
            } else {
                fold_indices(x)
            };
            (
                unary(*op, arg),
                Congruence {
                    op: FuncOp::Unary(*op),
                    child_proofs: vec![child],
                },
            )
        }
        E::Binary(op, x, y) => {
            let (a, p) = fold_indices(x);
            let (b, q) = fold_indices(y);
            (
                binary(*op, a, b),
                Congruence {
                    op: FuncOp::Binary(*op),
                    child_proofs: vec![p, q],
                },
            )
        }
        _ => (dup_expr(e), CanonEq),
    }
}

fn reducer(e: &E) -> Option<(B, u32, i64, &E)> {
    match e {
        E::ReduceSum {
            var_id,
            lo: 0,
            hi,
            body,
        } => Some((B::Add, *var_id, *hi, body)),
        E::ReduceMax {
            var_id,
            lo: 0,
            hi,
            body,
        } => Some((B::Max, *var_id, *hi, body)),
        E::ReduceMin {
            var_id,
            lo: 0,
            hi,
            body,
        } => Some((B::Min, *var_id, *hi, body)),
        _ => None,
    }
}
fn needs_rewrite(x: &E) -> bool {
    match x {
        E::Unary(U::Sigmoid | U::Silu | U::Rsqrt, _) => true,
        E::Unary(_, v) => needs_rewrite(v),
        E::Binary(_, a, b) | E::Ite(_, a, b) => needs_rewrite(a) || needs_rewrite(b),
        E::Const(_) | E::Atom(_) => false,
        _ => true,
    }
}
fn reverse(step: FuncProof) -> FuncProof {
    Sym {
        inner: Box::new(step),
    }
}

pub(super) fn derive(lhs: &E, rhs: &E) -> Result<FuncProof, String> {
    if let Some((op, id, n, body)) = reducer(rhs) {
        if let Some((_, iv, _, term)) = reducer(lhs) {
            if lhs == rhs && terms(body, op) >= 8 {
                return Ok(CanonEq);
            }
            if op == B::Add {
                return Ok(LoopInvariant {
                    iv_id: iv,
                    n_iters: u32::try_from(n).map_err(|_| "iteration count overflow")?,
                    inv_expr: dup_expr(rhs),
                    init_proof: Box::new(CanonEq),
                    step_proof: Box::new(derive(term, body)?),
                    exit_proof: Box::new(CanonEq),
                });
            }
            return Ok(Congruence {
                op: FuncOp::Reduce(op),
                child_proofs: vec![derive(term, body)?],
            });
        }
        if !(1..=512).contains(&n) {
            return Err(format!("explicit reduction expansion limit: {n} terms"));
        }
        let origin = match (
            first_load(&instantiate(body, id, 0)?),
            first_load(&instantiate(body, id, 1)?),
        ) {
            (Some((i, a)), Some((j, b))) if i == j && b != a => {
                b.checked_sub(a).map(|step| (i, a, step))
            }
            _ => None,
        };
        let mut partition = Partition {
            op,
            id,
            body,
            local: terms(body, op),
            origin,
            next: 0,
            n,
        };
        let (mid, tree, lanes) = partition.split(lhs)?;
        return Ok(Trans {
            mid,
            left: Box::new(lanes),
            right: Box::new(ReduceSplit { tree }),
        });
    }
    if lhs == rhs {
        return Ok(CanonEq);
    }
    Ok(match (lhs, rhs) {
        (E::Unary(op, x), E::Unary(other, y)) if op == other => Congruence {
            op: FuncOp::Unary(*op),
            child_proofs: vec![derive(x, y)?],
        },
        (_, E::Unary(U::Silu, x)) => reverse(SiluExpand { x: dup_expr(x) }),
        (_, E::Unary(U::Sigmoid, x)) => reverse(SigmoidExpand { x: dup_expr(x) }),
        (_, E::Unary(U::Rsqrt, x)) => reverse(RsqrtExpand { x: dup_expr(x) }),
        (E::Binary(B::Mul, x, y), E::Unary(U::Exp, z))
            if matches!(
                (&**x, &**y, &**z),
                (
                    E::Unary(U::Exp, _),
                    E::Unary(U::Exp, _),
                    E::Binary(B::Add, _, _)
                )
            ) =>
        {
            if let E::Binary(B::Add, a, b) = &**z {
                reverse(ExpAddMul {
                    a: dup_expr(a),
                    b: dup_expr(b),
                })
            } else {
                CanonEq
            }
        }
        (E::Binary(op, x, y), E::Binary(other, a, b)) if op == other && needs_rewrite(rhs) => {
            Congruence {
                op: FuncOp::Binary(*op),
                child_proofs: vec![derive(x, a)?, derive(y, b)?],
            }
        }
        (E::Ite(g, x, y), E::Ite(_, a, b)) => Congruence {
            op: FuncOp::Select(*g),
            child_proofs: vec![derive(x, a)?, derive(y, b)?],
        },
        (E::Binary(B::Add, _, _), E::Binary(B::Mul, _, _))
        | (E::Binary(B::Mul, _, _), E::Binary(B::Add, _, _)) => RatPolyEq,
        _ => CanonEq,
    })
}
