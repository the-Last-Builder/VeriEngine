//! Interpret an ordered graph at one fixed rank-one coordinate.
//! Unknown results belong to individual nodes, not to the whole prefix.
use super::domain::*;
use crate::numerics::affine::{self, Affine, Cell};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Cell identity is independent of its encoding. Interpret the original bits
/// at each leaf with that buffer's declaration, never the accumulator format.
pub open spec fn old_at(s: &OpSpec, inp: &InputState) -> spec_fn(Cell) -> real {
    |c: Cell|
        buffer_dtype_at(s, c.buffer as int).decode(
            old_bits(inp, c.buffer as int, seq![c.index as int]),
        )
}

/// The projection preserves typing and the defined real value. The original
/// expression's magnitude still bounds that value, even after cancellation.
pub open spec fn projects(s: &OpSpec, body: ValueId, i: u32, a: Affine) -> bool {
    &&& expr_sort(s, 1, Seq::empty(), &body) == Some(Sort::Real)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> match eval_expr(s, &inp, seq![i as int], Seq::empty(), &body) {
            Value::Real(n) => n.valid && abs(n.x) <= n.mag && n.x == affine::eval(
                a,
                old_at(s, &inp),
            ),
            _ => false,
        }
}

#[derive(Copy, Clone)]
enum Slot {
    Unknown,
    Int(i128),
    Real(Affine),
}

impl Slot {
    spec fn sort(self) -> Sort {
        match self {
            Slot::Int(_) => Sort::Int,
            Slot::Real(_) => Sort::Real,
            Slot::Unknown => Sort::Bool,
        }
    }

    spec fn represents(self, s: &OpSpec, inp: &InputState, v: Value) -> bool {
        match self {
            Slot::Unknown => false,
            Slot::Int(k) => v == Value::Int(k as int),
            Slot::Real(a) => v is Real && value_valid(v) && v->Real_0.x == affine::eval(
                a,
                old_at(s, inp),
            ),
        }
    }

    spec fn sound_in(self, s: &OpSpec, i: u32, env: Seq<Slot>, id: ValueId) -> bool {
        self !is Unknown ==> {
            &&& expr_sort(s, 1, sorts(env), &id) == Some(self.sort())
            &&& forall|inp: InputState, locals: Seq<Value>| #[trigger]
                in_scope(s, env, &inp, locals) ==> self.represents(
                    s,
                    &inp,
                    eval_expr(s, &inp, seq![i as int], locals, &id),
                )
        }
    }

    spec fn independent(self, s: &OpSpec, i: u32, id: ValueId) -> bool {
        forall|env: Seq<Slot>| #[trigger] self.sound_in(s, i, env, id)
    }

    spec fn sound(self, s: &OpSpec, i: u32, id: ValueId) -> bool {
        self.sound_in(s, i, Seq::empty(), id)
    }
}

// Slots form a stack, while the model puts the innermost binding first.
// Do not reconstruct a Number from its affine projection: in particular its
// magnitude may be strictly larger than the absolute value after cancellation.
spec fn sorts(env: Seq<Slot>) -> Seq<Sort> {
    Seq::new(env.len(), |d: int| env[env.len() - 1 - d].sort())
}

spec fn in_scope(s: &OpSpec, env: Seq<Slot>, inp: &InputState, locals: Seq<Value>) -> bool {
    &&& input_valid(s, inp)
    &&& locals.len() == env.len()
    &&& forall|d: int|
        0 <= d < locals.len() ==> env[env.len() - 1 - d].represents(s, inp, #[trigger] locals[d])
}

proof fn lemma_project(s: &OpSpec, i: u32, id: ValueId, a: Affine)
    requires
        Slot::Real(a).sound(s, i, id),
    ensures
        projects(s, id, i, a),
{
    assert(sorts(Seq::empty()) =~= Seq::<Sort>::empty());
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies Slot::Real(a).represents(
        s,
        &inp,
        eval_expr(s, &inp, seq![i as int], Seq::empty(), &id),
    ) by {
        assert(in_scope(s, Seq::empty(), &inp, Seq::empty()));
    }
}

spec fn prefix(s: &OpSpec, i: u32, slots: Seq<Slot>) -> bool {
    forall|k: int|
        0 <= k < slots.len() ==> (#[trigger] slots[k]).sound(
            s,
            i,
            ValueId { node: k as u32, output: 0 },
        )
}

proof fn lemma_read(s: &OpSpec, i: u32, env: Seq<Slot>, id: ValueId, index: ValueId, c: Cell)
    requires
        static_vectors(s),
        node_at(s.math.nodes@, id) == Some(Expr::Read { buf: c.buffer, index }),
        Slot::Int(c.index as i128).sound_in(s, i, env, index),
        c.buffer < s.domain.buffers@.len(),
        readable_buffer(s, c.buffer as int),
        c.index < vector_len(s, c.buffer as int),
    ensures
        forall|inp: InputState, locals: Seq<Value>| #[trigger]
            in_scope(s, env, &inp, locals) ==> eval_expr(s, &inp, seq![i as int], locals, &id)
                == Value::Real(exact(old_at(s, &inp)(c))),
{
    let b = c.buffer as int;
    assert forall|inp: InputState, locals: Seq<Value>| #[trigger]
        in_scope(s, env, &inp, locals) implies eval_expr(s, &inp, seq![i as int], locals, &id)
        == Value::Real(exact(old_at(s, &inp)(c))) by {
        lemma_vector_shape(s, &inp, b);
        lemma_vector_index(s, &inp, b, c.index as int);
        assert(buffer_input_ok(s, &inp, b));
        assert(eval_expr(s, &inp, seq![i as int], locals, &index) == Value::Int(c.index as int));
    }
}

proof fn lemma_product(a: Number, b: Number)
    requires
        abs(a.x) <= a.mag,
        abs(b.x) <= b.mag,
    ensures
        abs(a.times(b).x) <= a.times(b).mag,
{
    assert(-(a.mag * b.mag) <= a.x * b.x <= a.mag * b.mag) by (nonlinear_arith)
        requires
            -a.mag <= a.x <= a.mag,
            -b.mag <= b.x <= b.mag,
    ;
}

proof fn lemma_floor_pair(a: int, b: int, q: int, r: int)
    requires
        a == b * q + r,
        0 <= r < b || b < r <= 0,
    ensures
        int_floor_div(a, b) == q,
        a - b * int_floor_div(a, b) == r,
{
    let estimate = q as real;
    assert(estimate <= (a as real / b as real) < estimate + 1real) by (nonlinear_arith)
        requires
            estimate == q as real,
            a == b * q + r,
            0 <= r < b || b < r <= 0,
    ;
    let z = a as real / b as real;
    let actual = floor(z) as real;
    assert(actual <= z < actual + 1real);
    assert(int_floor_div(a, b) == q);
}

// Euclidean division leaves a nonnegative remainder. With a negative
// divisor, move a nonzero remainder into (b, 0) and lower the quotient.
fn index_div_mod(a: i128, b: i128, modulo: bool) -> (out: Option<i128>)
    ensures
        out is Some ==> b != 0 && out->Some_0 == if modulo {
            a - b * int_floor_div(a as int, b as int)
        } else {
            int_floor_div(a as int, b as int)
        },
{
    if b == 0 {
        return None;
    }
    if b == -1 {
        // MIN / -1 is unrepresentable, but its remainder is still zero.
        proof {
            lemma_floor_pair(a as int, -1, -(a as int), 0);
        }
        return if modulo {
            Some(0)
        } else {
            0i128.checked_sub(a)
        };
    }
    proof {
        let x = a as int;
        let d = b as int;
        let q = x / d;
        let r = x % d;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, d);
        assert(0 <= r && (r < d || r < -d)) by (nonlinear_arith)
            requires
                d != 0,
                r == x % d,
        ;
        assert(i128::MIN <= q <= i128::MAX) by (nonlinear_arith)
            requires
                i128::MIN <= x <= i128::MAX,
                d != -1,
                x == d * q + r,
                0 <= r && (r < d || r < -d),
        ;
        if d < 0 && r != 0 {
            assert(x == d * (q - 1) + (r + d)) by (nonlinear_arith)
                requires
                    x == d * q + r,
            ;
            lemma_floor_pair(x, d, q - 1, r + d);
        } else {
            lemma_floor_pair(x, d, q, r);
        }
    }
    if modulo {
        let Some(r) = a.checked_rem_euclid(b) else {
            return None;
        };
        if b < 0 && r != 0 {
            Some(r + b)
        } else {
            Some(r)
        }
    } else {
        let Some(q) = a.checked_div_euclid(b) else {
            return None;
        };
        if b < 0 && a.checked_rem_euclid(b) != Some(0) {
            q.checked_sub(1)
        } else {
            Some(q)
        }
    }
}

// Dense and sparse traversals use the same arithmetic and physical read rules.
fn step(
    s: &OpSpec,
    i: u32,
    Ghost(env): Ghost<Seq<Slot>>,
    Ghost(id): Ghost<ValueId>,
    op: Expr,
    left: Slot,
    right: Slot,
) -> (out: Slot)
    requires
        node_at(s.math.nodes@, id) == Some(op),
        static_vectors(s) ==> match op {
            Expr::Read { index, .. } => left.sound_in(s, i, env, index),
            Expr::Binary { lhs, rhs, .. } => left.sound_in(s, i, env, lhs) && right.sound_in(
                s,
                i,
                env,
                rhs,
            ),
            _ => true,
        },
    ensures
        static_vectors(s) ==> out.sound_in(s, i, env, id),
        static_vectors(s) && out is Int ==> match op {
            Expr::Binary { lhs, rhs, .. } => {
                &&& left is Int && right is Int
                &&& left.independent(s, i, lhs) && right.independent(s, i, rhs) ==> out.independent(
                    s,
                    i,
                    id,
                )
            },
            _ => out.independent(s, i, id),
        },
{
    match op {
        Expr::Coord { axis: 0 } => Slot::Int(i as i128),
        Expr::IntLit { int_val } => Slot::Int(int_val as i128),
        Expr::RealLit { real_val } => Slot::Real(affine::constant(real_val)),
        Expr::Length { buf, axis: 0 } => {
            let b = buf as usize;
            if b >= s.domain.buffers.len() {
                return Slot::Unknown;
            }
            let shape = &s.domain.buffers[b].shape;
            if shape.len() != 1 {
                return Slot::Unknown;
            }
            match &shape[0] {
                Extent::Const { val } => {
                    assert forall|inp: InputState, locals: Seq<Value>|
                        input_valid(s, &inp) && static_vectors(s) implies #[trigger] eval_expr(
                        s,
                        &inp,
                        seq![i as int],
                        locals,
                        &id,
                    ) == Value::Int(*val as int) by {
                        lemma_vector_shape(s, &inp, b as int);
                    }
                    Slot::Int(*val as i128)
                },
                _ => Slot::Unknown,
            }
        },
        Expr::Read { buf, index } => {
            let Slot::Int(k) = left else {
                return Slot::Unknown;
            };
            let b = buf as usize;
            if b >= s.domain.buffers.len() || b >= s.effects.access.len()
                || !matches!(s.effects.access[b], Access::In | Access::InOut) {
                return Slot::Unknown;
            }
            let decl = &s.domain.buffers[b];
            if !matches!(decl.dtype, Storage::F32 | Storage::Bf16) || decl.shape.len() != 1 {
                return Slot::Unknown;
            }
            let Extent::Const { val } = &decl.shape[0] else {
                return Slot::Unknown;
            };
            if k < 0 || k >= *val as i128 || k > u32::MAX as i128 {
                return Slot::Unknown;
            }
            let c = Cell { buffer: buf, index: k as u32 };
            proof {
                if static_vectors(s) {
                    lemma_read(s, i, env, id, index, c);
                }
            }
            Slot::Real(affine::variable(c))
        },
        Expr::Binary { binary_op, lhs, rhs } => {
            match (left, right) {
                (Slot::Int(a), Slot::Int(b)) => {
                    let v = match binary_op {
                        BinaryOp::Add => a.checked_add(b),
                        BinaryOp::Sub => a.checked_sub(b),
                        BinaryOp::Mul => a.checked_mul(b),
                        BinaryOp::FloorDiv => index_div_mod(a, b, false),
                        BinaryOp::Mod => index_div_mod(a, b, true),
                        BinaryOp::Min => Some(
                            if a <= b {
                                a
                            } else {
                                b
                            },
                        ),
                        BinaryOp::Max => Some(
                            if a >= b {
                                a
                            } else {
                                b
                            },
                        ),
                        _ => None,
                    };
                    match v {
                        Some(k) => {
                            proof {
                                if static_vectors(s) && left.independent(s, i, lhs)
                                    && right.independent(s, i, rhs) {
                                    assert forall|scope: Seq<Slot>| #[trigger]
                                        Slot::Int(k).sound_in(s, i, scope, id) by {
                                        assert(left.sound_in(s, i, scope, lhs));
                                        assert(right.sound_in(s, i, scope, rhs));
                                    }
                                }
                            }
                            Slot::Int(k)
                        },
                        None => Slot::Unknown,
                    }
                },
                (Slot::Real(a), Slot::Real(b)) => {
                    let v = match binary_op {
                        BinaryOp::Add => affine::add(a, b),
                        BinaryOp::Sub => affine::sub(a, b),
                        BinaryOp::Mul => affine::mul(a, b),
                        _ => None,
                    };
                    let Some(v) = v else {
                        return Slot::Unknown;
                    };
                    assert forall|inp: InputState, locals: Seq<Value>| #[trigger]
                        in_scope(s, env, &inp, locals) && static_vectors(s) implies match eval_expr(
                        s,
                        &inp,
                        seq![i as int],
                        locals,
                        &id,
                    ) {
                        Value::Real(n) => n.valid && abs(n.x) <= n.mag && n.x == affine::eval(
                            v,
                            old_at(s, &inp),
                        ),
                        _ => false,
                    } by {
                        let l = eval_expr(s, &inp, seq![i as int], locals, &lhs);
                        let r = eval_expr(s, &inp, seq![i as int], locals, &rhs);
                        assert(l is Real && r is Real);
                        lemma_product(l->Real_0, r->Real_0);
                    }
                    Slot::Real(v)
                },
                _ => Slot::Unknown,
            }
        },
        _ => Slot::Unknown,
    }
}

fn prefix_step(s: &OpSpec, i: u32, slots: &[Slot]) -> (out: Slot)
    requires
        slots.len() < s.math.nodes.len(),
        slots.len() <= u32::MAX,
        static_vectors(s) ==> prefix(s, i, slots@),
    ensures
        static_vectors(s) ==> out.sound(s, i, ValueId { node: slots.len() as u32, output: 0 }),
{
    let op = s.math.nodes[slots.len()];
    if !super::ordered(op, slots.len()) {
        return Slot::Unknown;
    }
    let ghost id = ValueId { node: slots.len() as u32, output: 0 };
    let (left, right) = match op {
        Expr::Read { index, .. } => (slots[index.node as usize], Slot::Unknown),
        Expr::Binary { lhs, rhs, .. } => (slots[lhs.node as usize], slots[rhs.node as usize]),
        _ => (Slot::Unknown, Slot::Unknown),
    };
    step(s, i, Ghost(Seq::empty()), Ghost(id), op, left, right)
}

/// Project a rank-one real body onto at most one old input cell. A missing
/// projection is inconclusive, including integer or coefficient overflow.
pub fn formula(s: &OpSpec, body: ValueId, i: u32) -> (out: Option<Affine>)
    ensures
        graph_ordered(s.math.nodes@) && static_vectors(s) ==> match out {
            Some(v) => projects(s, body, i, v),
            None => true,
        },
{
    let end = body.node as usize;
    if body.output != 0 || end >= s.math.nodes.len() {
        return None;
    }
    let mut slots = Vec::with_capacity(end);
    while slots.len() < end
        invariant
            end == body.node,
            end < s.math.nodes.len(),
            slots.len() <= end,
            static_vectors(s) ==> prefix(s, i, slots@),
        decreases end - slots.len(),
    {
        let value = prefix_step(s, i, &slots);
        slots.push(value);
    }
    match prefix_step(s, i, &slots) {
        Slot::Real(v) => {
            proof {
                if static_vectors(s) {
                    lemma_project(s, i, body, v);
                }
            }
            Some(v)
        },
        _ => None,
    }
}

proof fn lemma_at(
    s: &OpSpec,
    i: u32,
    env: Seq<Slot>,
    id: ValueId,
    selected: Slot,
    j: u32,
    value: ValueId,
    index: ValueId,
    extent: u64,
)
    requires
        node_at(s.math.nodes@, id) == Some(Expr::At { value, extent, index }),
        Slot::Int(j as i128).sound_in(s, i, env, index),
        j < extent,
        selected.sound_in(s, j, env, value),
    ensures
        selected.sound_in(s, i, env, id),
{
    if selected !is Unknown {
        assert forall|inp: InputState, locals: Seq<Value>| #[trigger]
            in_scope(s, env, &inp, locals) implies selected.represents(
            s,
            &inp,
            eval_expr(s, &inp, seq![i as int], locals, &id),
        ) by {
            assert(eval_expr(s, &inp, seq![i as int], locals, &index) == Value::Int(j as int));
            assert(eval_expr(s, &inp, seq![i as int], locals, &id) == eval_expr(
                s,
                &inp,
                seq![j as int],
                locals,
                &value,
            ));
        }
    }
}

// Direct mapped, local to one projection. Only successful, unscoped integer
// binaries can save work. Collisions replace entries, never establish identity.
#[derive(Copy, Clone)]
struct Entry {
    node: u32,
    coordinate: u32,
    value: i128,
    cost: u32,
    depth: u32,
}

impl Entry {
    spec fn valid(self, s: &OpSpec) -> bool {
        &&& self.cost > 0
        &&& static_vectors(s) ==> Slot::Int(self.value).independent(
            s,
            self.coordinate,
            ValueId { node: self.node, output: 0 },
        )
    }
}

// N = 0 specializes the ordinary walk without storage or lookups.
struct Memo<const N: usize> {
    entries: [Option<Entry>; N],
    saved: u32,
}

impl<const N: usize> Memo<N> {
    spec fn valid(&self, s: &OpSpec) -> bool {
        forall|k: int|
            0 <= k < N ==> match #[trigger] self.entries[k] {
                Some(entry) => entry.valid(s),
                None => true,
            }
    }

    fn remember(&mut self, Ghost(s): Ghost<&OpSpec>, entry: Entry)
        requires
            old(self).valid(s),
            entry.valid(s),
        ensures
            final(self).valid(s),
            final(self).saved == old(self).saved,
    {
        if N > 0 {
            let k = entry.node as usize % N;
            self.entries[k] = Some(entry);
        }
    }
}

fn visit<const N: usize>(
    s: &OpSpec,
    i: u32,
    id: ValueId,
    budget: u32,
    depth: u32,
    env: &mut Vec<Slot>,
    memo: &mut Memo<N>,
) -> (out: (Slot, u32, bool))
    requires
        id.output == 0,
        id.node < s.math.nodes.len(),
        old(memo).valid(s),
        old(memo).saved + budget <= u32::MAX,
    ensures
        out.1 <= budget,
        final(memo).valid(s),
        old(memo).saved <= final(memo).saved <= old(memo).saved + out.1,
        final(env)@ == old(env)@,
        static_vectors(s) ==> out.0.sound_in(s, i, old(env)@, id),
        static_vectors(s) && !out.2 && out.0 is Int ==> out.0.independent(s, i, id),
        out.0 !is Unknown ==> out.1 > 0,
    decreases depth, 1nat,
{
    if budget == 0 || depth == 0 {
        return (Slot::Unknown, 0, false);
    }
    // Replay the full charge, including previously saved descendants. With
    // less fuel or depth, walk normally to preserve exhaustion and its cost.

    if N > 0 {
        if let Some(hit) = memo.entries[id.node as usize % N] {
            if hit.node == id.node && hit.coordinate == i && hit.cost <= budget && hit.depth
                <= depth {
                memo.saved += hit.cost - 1;
                return (Slot::Int(hit.value), hit.cost, false);
            }
        }
    }
    let op = s.math.nodes[id.node as usize];
    if !super::ordered(op, id.node as usize) {
        return (Slot::Unknown, 1, false);
    }
    let (left, right, used, scoped) = match op {
        Expr::Read { index, .. } => {
            let (arg, count, nested) = visit(s, i, index, budget - 1, depth - 1, env, memo);
            (arg, Slot::Unknown, 1 + count, nested)
        },
        Expr::Binary { lhs, rhs, .. } => {
            let (a, count, first) = visit(s, i, lhs, budget - 1, depth - 1, env, memo);
            if matches!(a, Slot::Unknown) {
                return (Slot::Unknown, 1 + count, false);
            }
            if lhs.node == rhs.node {
                (a, a, 1 + count, first)
            } else {
                let (b, more, second) = visit(s, i, rhs, budget - 1 - count, depth - 1, env, memo);
                (a, b, 1 + count + more, first || second)
            }
        },
        Expr::At { value, extent, index } => {
            let (coordinate, n, _) = visit(s, i, index, budget - 1, depth - 1, env, memo);
            let Slot::Int(j) = coordinate else {
                return (Slot::Unknown, 1 + n, false);
            };
            if j < 0 || j >= extent as i128 || j > u32::MAX as i128 {
                return (Slot::Unknown, 1 + n, false);
            }
            let (selected, m, _) = visit(s, j as u32, value, budget - 1 - n, depth - 1, env, memo);
            proof {
                if static_vectors(s) {
                    lemma_at(s, i, env@, id, selected, j as u32, value, index, extent);
                }
            }
            return (selected, 1 + n + m, true);
        },
        Expr::Local { depth: d } if (d as usize) < env.len() => {
            let value = env[env.len() - 1 - d as usize];
            return (value, 1, true);
        },
        Expr::Fold { init, lo, hi, step } => {
            let (res, n) = iterate(s, i, id, lo, hi, Some(init), step, budget, depth, env, memo);
            return (res, n, true);
        },
        Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body } => {
            let (res, n) = iterate(s, i, id, lo, hi, None, body, budget, depth, env, memo);
            return (res, n, true);
        },
        _ => (Slot::Unknown, Slot::Unknown, 1, false),
    };
    let result = step(s, i, Ghost(env@), Ghost(id), op, left, right);
    if N > 0 && !scoped && used > 1 {
        if let Slot::Int(value) = result {
            memo.remember(
                Ghost(s),
                Entry { node: id.node, coordinate: i, value, cost: used, depth },
            );
        }
    }
    (result, used, scoped)
}

// A zero-trip fold needs only the sort of its step. Reuse the stack and
// its two current binders as sort witnesses through any nested loops. No
// arithmetic, range checks on read indices, or recurrence execution here.
fn sort_visit(
    s: &OpSpec,
    id: ValueId,
    budget: u32,
    depth: u32,
    env: &mut Vec<Slot>,
    index: i128,
    acc: Affine,
) -> (out: (Option<Sort>, u32))
    requires
        before(id, s.math.nodes@.len() as int),
    ensures
        out.1 <= budget,
        final(env)@ == old(env)@,
        out.0 != Some(Sort::Bool),
        static_vectors(s) && out.0 is Some ==> expr_sort(s, 1, sorts(old(env)@), &id) == out.0,
    decreases depth,
{
    if budget == 0 || depth == 0 {
        return (None, 0);
    }
    let op = s.math.nodes[id.node as usize];
    if !super::ordered(op, id.node as usize) {
        return (None, 1);
    }
    let mut used = 1u32;
    let ty = match op {
        Expr::Coord { axis: 0 } | Expr::IntLit { .. } => Some(Sort::Int),
        Expr::RealLit { .. } => Some(Sort::Real),
        Expr::Local { depth: d } if (d as usize) < env.len() => match env[env.len() - 1
            - d as usize] {
            Slot::Real(_) => Some(Sort::Real),
            Slot::Int(_) => Some(Sort::Int),
            Slot::Unknown => None,
        },
        Expr::Length { buf, axis: 0 } => {
            let b = buf as usize;
            if b < s.domain.buffers.len() && !s.domain.buffers[b].shape.is_empty() {
                Some(Sort::Int)
            } else {
                None
            }
        },
        Expr::At { index: arg, value, .. } => {
            let (a, n) = sort_visit(s, arg, budget - used, depth - 1, env, index, acc);
            used += n;
            if matches!(a, Some(Sort::Int)) {
                let (v, m) = sort_visit(s, value, budget - used, depth - 1, env, index, acc);
                used += m;
                v
            } else {
                None
            }
        },
        Expr::Read { buf, index: arg } => {
            let (a, n) = sort_visit(s, arg, budget - used, depth - 1, env, index, acc);
            used += n;
            let b = buf as usize;
            if matches!(a, Some(Sort::Int)) && b < s.domain.buffers.len() && b
                < s.effects.access.len()
                && matches!(s.domain.buffers[b].dtype, Storage::F32 | Storage::Bf16)
                && matches!(s.effects.access[b], Access::In | Access::InOut) {
                Some(Sort::Real)
            } else {
                None
            }
        },
        Expr::Binary {
            binary_op,
            lhs,
            rhs,
        } if matches!(
            binary_op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Min | BinaryOp::Max
                | BinaryOp::FloorDiv | BinaryOp::Mod
        ) => {
            let (a, n) = sort_visit(s, lhs, budget - used, depth - 1, env, index, acc);
            used += n;
            if matches!(binary_op, BinaryOp::FloorDiv | BinaryOp::Mod)
                && !matches!(a, Some(Sort::Int)) {
                None
            } else if a.is_none() || lhs.node == rhs.node {
                a
            } else {
                let (b, m) = sort_visit(s, rhs, budget - used, depth - 1, env, index, acc);
                used += m;
                match (a, b) {
                    (Some(Sort::Int), Some(Sort::Int)) => Some(Sort::Int),
                    (Some(Sort::Real), Some(Sort::Real)) => Some(Sort::Real),
                    _ => None,
                }
            }
        },
        Expr::Fold { lo, hi, step: body, .. }
        | Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body } => {
            let (a, n) = sort_visit(s, lo, budget - used, depth - 1, env, index, acc);
            used += n;
            if !matches!(a, Some(Sort::Int)) {
                return (None, used);
            }
            let (b, m) = sort_visit(s, hi, budget - used, depth - 1, env, index, acc);
            used += m;
            if !matches!(b, Some(Sort::Int)) {
                return (None, used);
            }
            if let Expr::Fold { init, .. } = op {
                let (seed, cost) = sort_visit(s, init, budget - used, depth - 1, env, index, acc);
                used += cost;
                if !matches!(seed, Some(Sort::Real)) {
                    return (None, used);
                }
                env.push(Slot::Real(acc));
            }
            env.push(Slot::Int(index));
            let (t, cost) = sort_visit(s, body, budget - used, depth - 1, env, index, acc);
            used += cost;
            proof {
                if op is Fold {
                    assert(sorts(env@) =~= seq![Sort::Int, Sort::Real] + sorts(old(env)@));
                } else {
                    assert(sorts(env@) =~= seq![Sort::Int] + sorts(old(env)@));
                }
            }
            env.pop();
            if matches!(op, Expr::Fold { .. }) {
                env.pop();
            }
            assert(env@ =~= old(env)@);
            if matches!(t, Some(Sort::Real)) {
                Some(Sort::Real)
            } else {
                None
            }
        },
        _ => None,
    };
    (ty, used)
}

spec fn frame(env: Seq<Slot>, k: i128, acc: Option<Affine>) -> Seq<Slot> {
    match acc {
        Some(a) => env.push(Slot::Real(a)).push(Slot::Int(k)),
        None => env.push(Slot::Int(k)),
    }
}

proof fn lemma_bind(
    s: &OpSpec,
    env: Seq<Slot>,
    inp: &InputState,
    locals: Seq<Value>,
    k: i128,
    acc: Option<Affine>,
    v: Value,
)
    requires
        in_scope(s, env, inp, locals),
        acc is Some ==> Slot::Real(acc->Some_0).represents(s, inp, v),
    ensures
        in_scope(
            s,
            frame(env, k, acc),
            inp,
            if acc is Some {
                seq![Value::Int(k as int), v] + locals
            } else {
                seq![Value::Int(k as int)] + locals
            },
        ),
{
    let inner = if acc is Some {
        seq![Value::Int(k as int), v] + locals
    } else {
        seq![Value::Int(k as int)] + locals
    };
    let stack = frame(env, k, acc);
    assert forall|d: int| 0 <= d < inner.len() implies stack[stack.len() - 1 - d].represents(
        s,
        inp,
        #[trigger] inner[d],
    ) by {
        if d >= inner.len() - locals.len() {
            let outer = d - (inner.len() - locals.len());
            assert(inner[d] == locals[outer]);
        }
    }
}

spec fn reduction(seed: Option<ValueId>) -> Option<ReduceKind> {
    if seed is Some {
        None
    } else {
        Some(ReduceKind::Sum)
    }
}

spec fn loop_node(lo: ValueId, hi: ValueId, seed: Option<ValueId>, body: ValueId) -> Expr {
    match seed {
        Some(init) => Expr::Fold { init, lo, hi, step: body },
        None => Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body },
    }
}

// The existential is the model's actual accumulator, including its magnitude.
// Running the unconsumed suffix from it must still yield the original node.
spec fn suffix(
    s: &OpSpec,
    i: u32,
    env: Seq<Slot>,
    id: ValueId,
    seed: Option<ValueId>,
    body: ValueId,
    k: int,
    h: int,
    acc: Affine,
) -> bool {
    forall|inp: InputState, locals: Seq<Value>| #[trigger]
        in_scope(s, env, &inp, locals) ==> exists|v: Value|
            Slot::Real(acc).represents(s, &inp, v) && #[trigger] eval_steps(
                s,
                s.math.nodes@,
                &inp,
                seq![i as int],
                locals,
                reduction(seed),
                body,
                k,
                h,
                v,
            ) == eval_expr(s, &inp, seq![i as int], locals, &id)
}

proof fn lemma_start(
    s: &OpSpec,
    i: u32,
    env: Seq<Slot>,
    id: ValueId,
    lo: ValueId,
    hi: ValueId,
    seed: Option<ValueId>,
    body: ValueId,
    l: i128,
    h: i128,
    acc: Affine,
)
    requires
        node_at(s.math.nodes@, id) == Some(loop_node(lo, hi, seed, body)),
        Slot::Int(l).sound_in(s, i, env, lo),
        Slot::Int(h).sound_in(s, i, env, hi),
        l <= h,
        match seed {
            Some(init) => Slot::Real(acc).sound_in(s, i, env, init),
            None => l < h && Slot::Real(acc).sound_in(s, i, frame(env, l, None), body),
        },
    ensures
        suffix(
            s,
            i,
            env,
            id,
            seed,
            body,
            if seed is Some {
                l as int
            } else {
                l + 1
            },
            h as int,
            acc,
        ),
        seed is None ==> expr_sort(s, 1, sorts(env), &id) == Some(Sort::Real),
{
    assert(sorts(frame(env, l, None)) =~= seq![Sort::Int] + sorts(env));
    let k = if seed is Some {
        l as int
    } else {
        l + 1
    };
    assert forall|inp: InputState, locals: Seq<Value>| #[trigger]
        in_scope(s, env, &inp, locals) implies exists|v: Value|
        Slot::Real(acc).represents(s, &inp, v) && #[trigger] eval_steps(
            s,
            s.math.nodes@,
            &inp,
            seq![i as int],
            locals,
            reduction(seed),
            body,
            k,
            h as int,
            v,
        ) == eval_expr(s, &inp, seq![i as int], locals, &id) by {
        let p = seq![i as int];
        let v = match seed {
            Some(init) => eval_expr(s, &inp, p, locals, &init),
            None => {
                lemma_bind(s, env, &inp, locals, l, None, Value::Invalid);
                eval_expr(s, &inp, p, seq![Value::Int(l as int)] + locals, &body)
            },
        };
        assert(Slot::Real(acc).represents(s, &inp, v));
        assert(eval_steps(s, s.math.nodes@, &inp, p, locals, reduction(seed), body, k, h as int, v)
            == eval_expr(s, &inp, p, locals, &id));
    }
}

proof fn lemma_unroll(
    s: &OpSpec,
    inp: &InputState,
    p: Seq<int>,
    locals: Seq<Value>,
    seed: Option<ValueId>,
    body: ValueId,
    k: int,
    h: int,
    v: Value,
    t: Value,
    w: Value,
)
    requires
        k < h,
        t == eval_expr(
            s,
            inp,
            p,
            if seed is Some {
                seq![Value::Int(k), v] + locals
            } else {
                seq![Value::Int(k)] + locals
            },
            &body,
        ),
        value_valid(t),
        w == (if seed is Some {
            t
        } else {
            value_add(v, t)
        }),
        value_valid(w),
    ensures
        eval_steps(s, s.math.nodes@, inp, p, locals, reduction(seed), body, k, h, v) == eval_steps(
            s,
            s.math.nodes@,
            inp,
            p,
            locals,
            reduction(seed),
            body,
            k + 1,
            h,
            w,
        ),
{
}

proof fn lemma_advance(
    s: &OpSpec,
    i: u32,
    env: Seq<Slot>,
    id: ValueId,
    seed: Option<ValueId>,
    body: ValueId,
    k: i128,
    h: i128,
    acc: Affine,
    term: Affine,
    next: Affine,
)
    requires
        k < h,
        suffix(s, i, env, id, seed, body, k as int, h as int, acc),
        Slot::Real(term).sound_in(
            s,
            i,
            frame(
                env,
                k,
                if seed is Some {
                    Some(acc)
                } else {
                    None
                },
            ),
            body,
        ),
        if seed is Some {
            next == term
        } else {
            forall|at: spec_fn(Cell) -> real| #[trigger]
                affine::eval(next, at) == affine::eval(acc, at) + affine::eval(term, at)
        },
    ensures
        suffix(s, i, env, id, seed, body, k + 1, h as int, next),
{
    hide(eval_node);
    assert forall|inp: InputState, locals: Seq<Value>| #[trigger]
        in_scope(s, env, &inp, locals) implies exists|w: Value|
        Slot::Real(next).represents(s, &inp, w) && #[trigger] eval_steps(
            s,
            s.math.nodes@,
            &inp,
            seq![i as int],
            locals,
            reduction(seed),
            body,
            k + 1,
            h as int,
            w,
        ) == eval_expr(s, &inp, seq![i as int], locals, &id) by {
        let p = seq![i as int];
        let v = choose|v: Value|
            Slot::Real(acc).represents(s, &inp, v) && #[trigger] eval_steps(
                s,
                s.math.nodes@,
                &inp,
                p,
                locals,
                reduction(seed),
                body,
                k as int,
                h as int,
                v,
            ) == eval_expr(s, &inp, p, locals, &id);
        lemma_bind(
            s,
            env,
            &inp,
            locals,
            k,
            if seed is Some {
                Some(acc)
            } else {
                None
            },
            v,
        );
        let inner = if seed is Some {
            seq![Value::Int(k as int), v] + locals
        } else {
            seq![Value::Int(k as int)] + locals
        };
        let t = eval_expr(s, &inp, p, inner, &body);
        assert(Slot::Real(term).represents(s, &inp, t));
        let w = if seed is Some {
            t
        } else {
            value_add(v, t)
        };
        assert(Slot::Real(next).represents(s, &inp, w));
        lemma_unroll(s, &inp, p, locals, seed, body, k as int, h as int, v, t, w);
        assert(eval_steps(
            s,
            s.math.nodes@,
            &inp,
            p,
            locals,
            reduction(seed),
            body,
            k + 1,
            h as int,
            w,
        ) == eval_expr(s, &inp, p, locals, &id));
    }
}

proof fn lemma_exit(
    s: &OpSpec,
    i: u32,
    env: Seq<Slot>,
    id: ValueId,
    seed: Option<ValueId>,
    body: ValueId,
    h: int,
    acc: Affine,
)
    requires
        suffix(s, i, env, id, seed, body, h, h, acc),
        expr_sort(s, 1, sorts(env), &id) == Some(Sort::Real),
    ensures
        Slot::Real(acc).sound_in(s, i, env, id),
{
    hide(eval_node);
    assert forall|inp: InputState, locals: Seq<Value>| #[trigger]
        in_scope(s, env, &inp, locals) implies Slot::Real(acc).represents(
        s,
        &inp,
        eval_expr(s, &inp, seq![i as int], locals, &id),
    ) by {
        let v = choose|v: Value|
            Slot::Real(acc).represents(s, &inp, v) && #[trigger] eval_steps(
                s,
                s.math.nodes@,
                &inp,
                seq![i as int],
                locals,
                reduction(seed),
                body,
                h,
                h,
                v,
            ) == eval_expr(s, &inp, seq![i as int], locals, &id);
        assert(v == eval_expr(s, &inp, seq![i as int], locals, &id));
    }
}

fn iterate<const N: usize>(
    s: &OpSpec,
    i: u32,
    id: ValueId,
    lo: ValueId,
    hi: ValueId,
    seed: Option<ValueId>,
    body: ValueId,
    budget: u32,
    depth: u32,
    env: &mut Vec<Slot>,
    memo: &mut Memo<N>,
) -> (out: (Slot, u32))
    requires
        node_at(s.math.nodes@, id) == Some(loop_node(lo, hi, seed, body)),
        budget > 0,
        depth > 0,
        old(memo).valid(s),
        old(memo).saved + budget <= u32::MAX,
    ensures
        out.1 <= budget,
        final(memo).valid(s),
        old(memo).saved <= final(memo).saved <= old(memo).saved + out.1,
        final(env)@ == old(env)@,
        static_vectors(s) ==> out.0.sound_in(s, i, old(env)@, id),
        out.1 > 0,
    decreases depth, 0nat,
{
    let (lower, n, _) = visit(s, i, lo, budget - 1, depth - 1, env, memo);
    let Slot::Int(l) = lower else {
        return (Slot::Unknown, 1 + n);
    };
    let (upper, m, _) = visit(s, i, hi, budget - 1 - n, depth - 1, env, memo);
    let mut used = 1 + n + m;
    let Slot::Int(h) = upper else {
        return (Slot::Unknown, used);
    };
    if l > h || (l == h && seed.is_none()) {
        return (Slot::Unknown, used);
    }
    // Every trip needs at least one body visit, including the first term
    // of a sum. Reject impossible ranges before spending fuel on the seed.

    let Some(trips) = h.checked_sub(l) else {
        return (Slot::Unknown, used);
    };
    if trips > (budget - used) as i128 {
        return (Slot::Unknown, used);
    }
    let (initial, count, _) = match seed {
        Some(init) => visit(s, i, init, budget - used, depth - 1, env, memo),
        None => {
            env.push(Slot::Int(l));
            let result = visit(s, i, body, budget - used, depth - 1, env, memo);
            env.pop();
            assert(env@ =~= old(env)@);
            result
        },
    };
    used += count;
    let Slot::Real(mut acc) = initial else {
        return (Slot::Unknown, used);
    };
    let mut k = if seed.is_some() {
        l
    } else {
        l + 1
    };
    proof {
        if static_vectors(s) {
            lemma_start(s, i, env@, id, lo, hi, seed, body, l, h, acc);
        }
    }
    if l == h {
        // A skipped step must type-check, but its value may be undefined.
        env.push(Slot::Real(acc));
        env.push(Slot::Int(l));
        let (ty, cost) = sort_visit(s, body, budget - used, depth - 1, env, l, acc);
        assert(sorts(env@) =~= seq![Sort::Int, Sort::Real] + sorts(old(env)@));
        env.pop();
        env.pop();
        assert(env@ =~= old(env)@);
        used += cost;
        if !matches!(ty, Some(Sort::Real)) {
            return (Slot::Unknown, used);
        }
    }
    while k < h
        invariant
            env@ == old(env)@,
            before(body, s.math.nodes@.len() as int),
            depth > 0,
            1 <= used <= budget,
            memo.valid(s),
            old(memo).saved <= memo.saved <= old(memo).saved + used,
            old(memo).saved + budget <= u32::MAX,
            l <= k <= h,
            seed is None ==> l < k,
            static_vectors(s) ==> suffix(s, i, env@, id, seed, body, k as int, h as int, acc),
            static_vectors(s) && (l < k || l == h) ==> expr_sort(s, 1, sorts(env@), &id) == Some(
                Sort::Real,
            ),
            static_vectors(s) && seed is Some ==> {
                &&& node_at(s.math.nodes@, id) == Some(loop_node(lo, hi, seed, body))
                &&& expr_sort(s, 1, sorts(env@), &lo) == Some(Sort::Int)
                &&& expr_sort(s, 1, sorts(env@), &hi) == Some(Sort::Int)
                &&& expr_sort(s, 1, sorts(env@), &seed->Some_0) == Some(Sort::Real)
            },
        decreases budget - used,
    {
        if seed.is_some() {
            env.push(Slot::Real(acc));
        }
        env.push(Slot::Int(k));
        let (value, cost, _) = visit(s, i, body, budget - used, depth - 1, env, memo);
        assert(env@ == frame(
            old(env)@,
            k,
            if seed is Some {
                Some(acc)
            } else {
                None
            },
        ));
        if seed.is_some() {
            assert(sorts(env@) =~= seq![Sort::Int, Sort::Real] + sorts(old(env)@));
        }
        env.pop();
        if seed.is_some() {
            env.pop();
        }
        assert(env@ =~= old(env)@);
        used += cost;
        let Slot::Real(term) = value else {
            return (Slot::Unknown, used);
        };
        let next = if seed.is_some() {
            term
        } else {
            let Some(sum) = affine::add(acc, term) else {
                return (Slot::Unknown, used);
            };
            sum
        };
        proof {
            if static_vectors(s) {
                lemma_advance(s, i, env@, id, seed, body, k, h, acc, term, next);
            }
        }
        acc = next;
        k += 1;
    }
    proof {
        if static_vectors(s) {
            lemma_exit(s, i, env@, id, seed, body, h as int, acc);
        }
    }
    (Slot::Real(acc), used)
}

/// Visit only the requested dependencies, up to 32 nodes deep. The count
/// charges each fetch, including repeated visits through separate branches.
/// Identical operands of one binary node share a visit. The same budget pays for
/// bounds, seed, each executed step, and typing any skipped step. Exhaustion is
/// inconclusive; this function never consumes another traversal's allowance.
/// The final flag on success records whether the dependency walk used a
/// coordinate change or a binder. Only scheduling uses it, never evidence.
pub fn project(s: &OpSpec, body: ValueId, i: u32, budget: u32) -> (out: (Option<Affine>, u32, bool))
    ensures
        out.1 <= budget,
        static_vectors(s) && out.0 is Some ==> projects(s, body, i, out.0->Some_0),
{
    let (value, _, scoped, used) = project_with::<0>(s, body, i, budget);
    (value, used, scoped)
}

/// As `project`, with bounded reuse of integer subterms independent of all
/// binders at the current coordinate. Returns the projection, actual visits
/// (one per hit), scoped flag and traversal charge without reuse.
pub fn project_shared(s: &OpSpec, body: ValueId, i: u32, budget: u32) -> (out: (
    Option<Affine>,
    u32,
    bool,
    u32,
))
    ensures
        out.1 <= out.3 <= budget,
        static_vectors(s) && out.0 is Some ==> projects(s, body, i, out.0->Some_0),
{
    project_with::<32>(s, body, i, budget)
}

fn project_with<const N: usize>(s: &OpSpec, body: ValueId, i: u32, budget: u32) -> (out: (
    Option<Affine>,
    u32,
    bool,
    u32,
))
    ensures
        out.1 <= out.3 <= budget,
        static_vectors(s) && out.0 is Some ==> projects(s, body, i, out.0->Some_0),
{
    if body.output != 0 || body.node as usize >= s.math.nodes.len() || budget == 0 {
        return (None, 0, false, 0);
    }
    let mut env = Vec::new();
    let mut memo = Memo { entries: [None;N], saved: 0 };
    let (slot, used, scoped) = visit(s, i, body, budget, 32, &mut env, &mut memo);
    let actual = used - memo.saved;
    match slot {
        Slot::Real(v) => {
            proof {
                if static_vectors(s) {
                    lemma_project(s, i, body, v);
                }
            }
            (Some(v), actual, scoped, used)
        },
        _ => (None, actual, false, used),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::CoreDy;

    fn id(node: u32) -> ValueId {
        ValueId { node, output: 0 }
    }

    fn binary(binary_op: BinaryOp, lhs: u32, rhs: u32) -> Expr {
        Expr::Binary {
            binary_op,
            lhs: id(lhs),
            rhs: id(rhs),
        }
    }

    fn graph(nodes: Vec<Expr>) -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: [7, 1 << 32, 7]
                    .into_iter()
                    .map(|val| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
            },
            effects: Effects {
                access: vec![Access::In, Access::InOut, Access::Out],
                null_slot_protected: vec![false; 3],
            },
            math: Math {
                nodes,
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![],
            },
        }
    }

    fn fold(init: u32, lo: u32, hi: u32, step: u32) -> Expr {
        Expr::Fold {
            init: id(init),
            lo: id(lo),
            hi: id(hi),
            step: id(step),
        }
    }

    fn sum(lo: u32, hi: u32, body: u32) -> Expr {
        Expr::Reduce {
            kind: ReduceKind::Sum,
            lo: id(lo),
            hi: id(hi),
            body: id(body),
        }
    }

    fn compare_walks(s: &OpSpec, body: u32, i: u32, budget: u32) -> (Option<Affine>, u32) {
        let (plain, cost, scoped) = project(s, id(body), i, budget);
        let (shared, actual, flag, charge) = project_shared(s, id(body), i, budget);
        assert_eq!((charge, flag), (cost, scoped));
        assert!(actual <= charge && charge <= budget);
        match (plain, shared) {
            (Some(a), Some(b)) => assert!(affine::equivalent(a, b)),
            (None, None) => {}
            _ => panic!("sharing changed projection success at budget {budget}"),
        }
        (shared, actual)
    }

    #[test]
    fn mixed_product_retains_both_original_cells() {
        let mut s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 0,
                index: id(0),
            },
            Expr::Read {
                buf: 1,
                index: id(0),
            },
            binary(BinaryOp::Mul, 1, 2),
        ]);
        s.domain.buffers[0].dtype = Storage::Bf16;
        let (value, _) = compare_walks(&s, 3, 6, 32);
        let left = affine::variable(Cell {
            buffer: 0,
            index: 6,
        });
        let right = affine::variable(Cell {
            buffer: 1,
            index: 6,
        });
        assert!(affine::equivalent(
            value.unwrap(),
            affine::mul(left, right).unwrap()
        ));
        assert!(compare_walks(&s, 3, 7, 32).0.is_none());
        s.effects.access[0] = Access::Out;
        assert!(compare_walks(&s, 3, 6, 32).0.is_none());
        s.effects.access[0] = Access::In;
        s.domain.buffers[0].dtype = Storage::U16;
        assert!(compare_walks(&s, 3, 6, 32).0.is_none());
    }

    #[test]
    fn shared_row_base_saves_visits_without_extending_the_budget() {
        let s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::Length { buf: 0, axis: 0 },
            binary(BinaryOp::FloorDiv, 0, 1),
            binary(BinaryOp::Mul, 2, 1),
            Expr::Local { depth: 0 },
            binary(BinaryOp::Add, 3, 4),
            Expr::Read {
                buf: 1,
                index: id(5),
            },
            Expr::IntLit { int_val: 0 },
            sum(7, 1, 6),
        ]);
        // Three visits for the sum and bounds, eight per read. Reuse the
        // five-node row base as one visit on each of six subsequent trips.
        let full = 3 + 7 * 8;
        assert_eq!(project(&s, id(8), 16, full).1, full);
        for budget in 0..full {
            assert!(compare_walks(&s, 8, 16, budget).0.is_none());
        }
        let (value, actual) = compare_walks(&s, 8, 16, full);
        let row = value.unwrap();
        assert_eq!(
            row.variable,
            Some(Cell {
                buffer: 1,
                index: 14
            })
        );
        assert_eq!((row.run.stride, row.run.last), (1, 6));
        assert_eq!(actual, full - 6 * 4);
    }

    #[test]
    fn shared_nested_bounds_do_not_capture_shadowed_locals() {
        // The same k+1 denotes an outer upper bound and an inner read index.
        let s = graph(vec![
            Expr::IntLit { int_val: 0 },
            Expr::IntLit { int_val: 1 },
            Expr::IntLit { int_val: 3 },
            Expr::Local { depth: 0 },
            binary(BinaryOp::Add, 3, 1),
            Expr::Coord { axis: 0 },
            binary(BinaryOp::Mul, 5, 2),
            binary(BinaryOp::Add, 6, 4),
            Expr::Read {
                buf: 1,
                index: id(7),
            },
            sum(0, 4, 8),
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
            fold(10, 0, 2, 9),
        ]);
        let (value, actual) = compare_walks(&s, 11, 2, 200);
        let row = value.unwrap();
        assert_eq!(
            row.variable,
            Some(Cell {
                buffer: 1,
                index: 7
            })
        );
        assert_eq!((row.run.stride, row.run.last), (1, 2));
        assert!(actual < project(&s, id(11), 2, 200).1);
    }

    #[test]
    fn shared_application_keys_the_selected_coordinate() {
        let s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Add, 0, 1),
            Expr::At {
                value: id(2),
                extent: 7,
                index: id(2),
            },
            Expr::Read {
                buf: 0,
                index: id(3),
            },
        ]);
        let (value, actual) = compare_walks(&s, 4, 3, 8);
        assert_eq!(
            value.unwrap().variable,
            Some(Cell {
                buffer: 0,
                index: 5
            })
        );
        assert_eq!(actual, 8);
        assert!(compare_walks(&s, 4, 5, 8).0.is_none());
    }

    #[test]
    fn shared_shallow_success_cannot_bypass_the_depth_limit() {
        let mut nodes = vec![
            Expr::Coord { axis: 0 },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Add, 0, 1),
            Expr::Read {
                buf: 0,
                index: id(2),
            },
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
        ];
        let mut rhs = 3;
        for _ in 0..29 {
            nodes.push(binary(BinaryOp::Add, rhs, 4));
            rhs = nodes.len() as u32 - 1;
        }
        nodes.push(binary(BinaryOp::Add, 3, rhs));
        assert!(compare_walks(&graph(nodes), rhs + 1, 1, 100).0.is_none());
    }

    #[test]
    fn signed_index_quotients_round_down_and_remainders_follow_the_divisor() {
        for (a, b, q, r) in [
            (5, 2, 2, 1),
            (-5, 2, -3, 1),
            (5, -2, -3, -1),
            (-5, -2, 2, -1),
            (-6, 2, -3, 0),
            (6, -2, -3, 0),
            (-6, -2, 3, 0),
            (0, -2, 0, 0),
        ] {
            let s = graph(vec![
                Expr::IntLit { int_val: a },
                Expr::IntLit { int_val: b },
                Expr::IntLit { int_val: 3 },
                binary(BinaryOp::FloorDiv, 0, 1),
                binary(BinaryOp::Mod, 0, 1),
                binary(BinaryOp::Add, 3, 2),
                binary(BinaryOp::Add, 4, 2),
                Expr::Read {
                    buf: 0,
                    index: id(5),
                },
                Expr::Read {
                    buf: 0,
                    index: id(6),
                },
            ]);
            for (node, result) in [(7, q), (8, r)] {
                let cell = Cell {
                    buffer: 0,
                    index: (result + 3) as u32,
                };
                let (value, used, _) = project(&s, id(node), 0, 6);
                assert_eq!(used, 6);
                for v in [formula(&s, id(node), 0), value] {
                    assert!(affine::equivalent(v.unwrap(), affine::variable(cell)));
                }
            }
        }
    }

    #[test]
    fn index_division_never_wraps_or_discards_a_defined_remainder() {
        let s = graph(vec![
            Expr::IntLit { int_val: i64::MIN },
            binary(BinaryOp::Mul, 0, 0),
            Expr::IntLit { int_val: -2 },
            binary(BinaryOp::Mul, 1, 2), // i128::MIN
            Expr::IntLit { int_val: -1 },
            binary(BinaryOp::FloorDiv, 3, 4),
            binary(BinaryOp::Sub, 5, 5),
            Expr::Read {
                buf: 0,
                index: id(6),
            },
            binary(BinaryOp::Mod, 3, 4),
            Expr::Read {
                buf: 0,
                index: id(8),
            },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Mod, 10, 3),
            binary(BinaryOp::Sub, 11, 3),
            Expr::Read {
                buf: 0,
                index: id(12),
            },
            binary(BinaryOp::FloorDiv, 10, 3),
            binary(BinaryOp::Add, 14, 10),
            Expr::Read {
                buf: 0,
                index: id(15),
            },
            Expr::IntLit { int_val: 3 },
            binary(BinaryOp::Mod, 3, 17),
            Expr::Read {
                buf: 0,
                index: id(18),
            },
        ]);
        assert!(formula(&s, id(7), 0).is_none());
        assert!(project(&s, id(7), 0, 32).0.is_none());
        for (node, index) in [(9, 0), (13, 1), (16, 0), (19, 1)] {
            for v in [formula(&s, id(node), 0), project(&s, id(node), 0, 32).0] {
                assert_eq!(v.unwrap().variable, Some(Cell { buffer: 0, index }));
            }
        }
    }

    #[test]
    fn logical_peer_application_flips_one_coordinate_bit() {
        for stride in [1, 2, 4, 8, 16] {
            // i + stride - 2 * stride * ((i / stride) % 2)
            let s = graph(vec![
                Expr::Coord { axis: 0 },
                Expr::IntLit { int_val: stride },
                Expr::IntLit { int_val: 2 },
                binary(BinaryOp::FloorDiv, 0, 1),
                binary(BinaryOp::Mod, 3, 2),
                binary(BinaryOp::Mul, 2, 1),
                binary(BinaryOp::Mul, 5, 4),
                binary(BinaryOp::Add, 0, 1),
                binary(BinaryOp::Sub, 7, 6),
                Expr::Read {
                    buf: 1,
                    index: id(0),
                },
                Expr::At {
                    value: id(9),
                    extent: 64,
                    index: id(8),
                },
            ]);
            for i in 0..64 {
                let (v, used, _) = project(&s, id(10), i, 16);
                assert_eq!(used, 16);
                assert!(affine::equivalent(
                    v.unwrap(),
                    affine::variable(Cell {
                        buffer: 1,
                        index: i ^ stride as u32,
                    })
                ));
            }
            assert!(project(&s, id(10), 0, 15).0.is_none());
            assert!(project(&s, id(10), 64, 16).0.is_none());
        }
    }

    #[test]
    fn only_skipped_integer_division_can_ignore_a_zero_divisor() {
        for op in [BinaryOp::FloorDiv, BinaryOp::Mod] {
            let s = graph(vec![
                Expr::IntLit { int_val: 0 },
                Expr::IntLit { int_val: 1 },
                Expr::RealLit {
                    real_val: CoreDy { m: 5, e: -1 },
                },
                Expr::Local { depth: 2 }, // outer index
                Expr::Local { depth: 1 }, // inner accumulator
                binary(op, 3, 0),
                binary(op, 0, 0),
                binary(op, 4, 4),
                binary(op, 3, 4),
                Expr::Read {
                    buf: 0,
                    index: id(5),
                },
                Expr::Read {
                    buf: 0,
                    index: id(6),
                },
                Expr::Read {
                    buf: 0,
                    index: id(8),
                },
                fold(2, 0, 1, 9),
                fold(2, 0, 1, 10),
                fold(2, 0, 1, 7),
                fold(2, 0, 1, 11),
                fold(2, 0, 0, 12),
                fold(2, 0, 0, 13),
                fold(2, 0, 0, 14),
                fold(2, 0, 0, 15),
                fold(2, 0, 1, 12),
                binary(op, 2, 2),
            ]);
            for (node, budget) in [(16, 12), (17, 11)] {
                let (v, used, _) = project(&s, id(node), 0, budget);
                assert_eq!(used, budget);
                assert_eq!(v.unwrap().bias, CoreDy { m: 5, e: -1 });
                assert!(project(&s, id(node), 0, budget - 1).0.is_none());
            }
            for node in [10, 18, 19, 20, 21] {
                assert!(project(&s, id(node), 0, 32).0.is_none());
                assert!(formula(&s, id(node), 0).is_none());
            }
        }
    }

    #[test]
    fn application_checks_the_index_even_when_its_producer_is_closed() {
        let s = graph(vec![
            Expr::RealLit {
                real_val: CoreDy { m: 9, e: -1 },
            },
            Expr::IntLit { int_val: -1 },
            Expr::IntLit { int_val: 1 },
            Expr::IntLit { int_val: 0 },
            Expr::At {
                value: id(0),
                extent: 1,
                index: id(1),
            },
            Expr::At {
                value: id(0),
                extent: 1,
                index: id(2),
            },
            Expr::At {
                value: id(0),
                extent: 1,
                index: id(3),
            },
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 0,
                index: id(7),
            },
            Expr::At {
                value: id(8),
                extent: 4,
                index: id(2),
            },
        ]);
        for bad in [4, 5] {
            assert_eq!(project(&s, id(bad), 3, 10).1, 2);
            assert!(project(&s, id(bad), 3, 10).0.is_none());
        }
        assert_eq!(
            project(&s, id(6), 3, 3).0.unwrap().bias,
            CoreDy { m: 9, e: -1 }
        );
        assert!(project(&s, id(9), 3, 3).0.is_none());
        assert_eq!(
            project(&s, id(9), 3, 4).0.unwrap().variable,
            Some(Cell {
                buffer: 0,
                index: 1
            })
        );
    }

    #[test]
    fn fold_updates_the_old_cell_and_charges_each_step() {
        let s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 1,
                index: id(0),
            },
            Expr::IntLit { int_val: -1 },
            Expr::IntLit { int_val: 2 },
            Expr::Local { depth: 1 },
            Expr::RealLit {
                real_val: CoreDy { m: 3, e: -2 },
            },
            binary(BinaryOp::Add, 4, 5),
            fold(1, 2, 3, 6),
            binary(BinaryOp::Sub, 7, 5),
        ]);
        for budget in 0..14 {
            let (value, used, _) = project(&s, id(7), 6, budget);
            assert!(value.is_none());
            assert_eq!(used, if (3..6).contains(&budget) { 3 } else { budget });
        }
        let (value, used, _) = project(&s, id(7), 6, 14);
        assert_eq!(used, 14);
        assert!(affine::equivalent(
            value.unwrap(),
            Affine {
                bias: CoreDy { m: 9, e: -2 },
                ..affine::variable(Cell {
                    buffer: 1,
                    index: 6
                })
            }
        ));
        let outer = project(&s, id(8), 6, 16).0.unwrap();
        assert!(affine::equivalent(
            outer,
            Affine {
                bias: CoreDy { m: 3, e: -1 },
                ..value.unwrap()
            }
        ));
    }

    #[test]
    fn empty_fold_types_but_does_not_execute_its_step() {
        let s = graph(vec![
            Expr::Length { buf: 0, axis: 0 },
            Expr::RealLit {
                real_val: CoreDy { m: 5, e: -1 },
            },
            Expr::Local { depth: 0 },
            Expr::Read {
                buf: 0,
                index: id(2),
            },
            Expr::Local { depth: 2 },
            fold(1, 0, 0, 3),
            fold(1, 0, 0, 2),
            fold(1, 0, 0, 4),
            Expr::Read {
                buf: 0,
                index: id(0),
            },
            fold(8, 0, 0, 3),
            binary(BinaryOp::Add, 1, 2),
            fold(1, 0, 0, 10),
        ]);
        let (value, used, _) = project(&s, id(5), 0, 6);
        assert_eq!(used, 6);
        assert!(affine::equivalent(
            value.unwrap(),
            formula(&s, id(1), 0).unwrap()
        ));
        assert!(project(&s, id(5), 0, 5).0.is_none());
        for node in [6, 7, 9, 11] {
            assert!(project(&s, id(node), 0, 100).0.is_none());
        }
    }

    #[test]
    fn seedless_prefix_sum_has_no_accumulator_binding_or_identity() {
        let s = graph(vec![
            Expr::IntLit { int_val: 0 },
            Expr::Coord { axis: 0 },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Add, 1, 2),
            Expr::RealLit {
                real_val: CoreDy { m: -1, e: -2 },
            },
            sum(0, 3, 4),
            sum(0, 0, 4),
            sum(2, 0, 4),
            fold(4, 2, 0, 4),
            Expr::Local { depth: 1 },
            sum(0, 3, 9),
            fold(9, 0, 2, 9),
            Expr::IntLit { int_val: i64::MAX },
            sum(0, 12, 4),
        ]);
        for i in [0, 1, 5] {
            let (value, used, _) = project(&s, id(5), i, 50);
            assert_eq!(used, 6 + i);
            assert!(affine::equivalent(
                value.unwrap(),
                affine::constant(CoreDy {
                    m: -i128::from(i + 1),
                    e: -2
                })
            ));
        }
        for node in [6, 7, 8, 9, 10, 11] {
            assert!(project(&s, id(node), 1, 100).0.is_none());
        }
        let (limited, used, _) = project(&s, id(13), 0, u32::MAX);
        assert!(limited.is_none());
        assert_eq!(used, 3);
    }

    #[test]
    fn sum_uses_checked_index_arithmetic_and_caps_depth() {
        let mut s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Add, 0, 1),
            Expr::IntLit { int_val: 2 },
            Expr::Local { depth: 0 },
            binary(BinaryOp::Mul, 4, 3),
            Expr::Read {
                buf: 0,
                index: id(5),
            },
            sum(0, 2, 6),
        ]);
        let value = project(&s, id(7), 3, 30).0.unwrap();
        assert!(affine::equivalent(
            value,
            affine::variable(Cell {
                buffer: 0,
                index: 6
            })
        ));
        assert!(project(&s, id(7), 4, 30).0.is_none());
        for node in 7..47 {
            s.math.nodes.push(binary(BinaryOp::Add, node, node));
        }
        let (limited, used, _) = project(&s, id(47), 3, u32::MAX);
        assert!(limited.is_none());
        assert_eq!(used, 32);
    }

    #[test]
    fn nested_loop_reads_use_the_current_index_and_outer_accumulator() {
        let s = graph(vec![
            Expr::IntLit { int_val: 0 },
            Expr::IntLit { int_val: 1 },
            Expr::Length { buf: 0, axis: 0 },
            Expr::Local { depth: 1 },
            Expr::Local { depth: 2 },
            binary(BinaryOp::Sub, 2, 3),
            binary(BinaryOp::Sub, 5, 1),
            Expr::Read {
                buf: 0,
                index: id(6),
            },
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
            binary(BinaryOp::Mul, 4, 8),
            binary(BinaryOp::Add, 9, 7),
            sum(0, 1, 10),
            fold(8, 0, 2, 11),
            Expr::Local { depth: 0 },
            Expr::Read {
                buf: 0,
                index: id(13),
            },
            sum(0, 2, 14),
        ]);
        let value = project(&s, id(12), 5, 200).0.unwrap();
        assert!(affine::equivalent(
            value,
            affine::variable(Cell {
                buffer: 0,
                index: 0
            })
        ));
        let (multi, used, _) = project(&s, id(15), 5, 200);
        let multi = multi.unwrap();
        assert_eq!(
            multi.variable,
            Some(Cell {
                buffer: 0,
                index: 0
            })
        );
        assert_eq!(multi.run.last, 6);
        assert_eq!(multi.run.stride, 1);
        assert_eq!(multi.run.pair, None);
        // The seventh term is necessary; an exhausted walk must not
        // return a six-cell prefix as the complete sum.
        assert_eq!(used, 17);
        assert!(project(&s, id(15), 5, used - 1).0.is_none());
    }

    #[test]
    fn sparse_read_and_dyad_charge_only_dependencies() {
        let mut nodes = vec![Expr::Local { depth: 0 }; 4096];
        nodes.extend([
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 0,
                index: id(4096),
            },
            Expr::RealLit {
                real_val: CoreDy { m: -3, e: -1 },
            },
            binary(BinaryOp::Sub, 4097, 4098),
        ]);
        let s = graph(nodes);
        let body = id(4099);
        for budget in [0, 1, 2, 3] {
            let (value, used, _) = project(&s, body, 6, budget);
            assert!(value.is_none());
            assert_eq!(used, budget);
        }
        for budget in [4, u32::MAX] {
            let (value, used, _) = project(&s, body, 6, budget);
            assert_eq!(used, 4);
            let value = value.unwrap();
            assert!(affine::equivalent(value, formula(&s, body, 6).unwrap()));
            assert!(affine::equivalent(
                value,
                Affine {
                    bias: CoreDy { m: 3, e: -1 },
                    ..affine::variable(Cell {
                        buffer: 0,
                        index: 6
                    })
                }
            ));
        }
    }

    #[test]
    fn sparse_shared_branches_spend_one_budget() {
        let mut s = graph(vec![
            Expr::RealLit {
                real_val: CoreDy { m: 1, e: 0 },
            },
            binary(BinaryOp::Add, 0, 0),
            binary(BinaryOp::Add, 1, 0),
        ]);
        let (value, used, _) = project(&s, id(2), 0, 4);
        assert_eq!(used, 4);
        assert!(affine::equivalent(
            value.unwrap(),
            formula(&s, id(2), 0).unwrap()
        ));
        for node in 3..=30 {
            s.math.nodes.push(binary(BinaryOp::Add, node - 1, node - 2));
        }
        let (value, used, _) = project(&s, id(30), 0, 97);
        assert!(value.is_none());
        assert_eq!(used, 97);
    }

    #[test]
    fn sparse_rejects_unsupported_and_malformed_dependencies() {
        let s = graph(vec![
            Expr::Local { depth: 0 },
            binary(BinaryOp::Add, 2, 2),
            binary(BinaryOp::Add, 1, 1),
            binary(BinaryOp::Sub, 3, 3),
            Expr::Read {
                buf: 0,
                index: id(u32::MAX),
            },
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 0,
                index: ValueId { node: 5, output: 1 },
            },
        ]);
        for node in [0, 1, 2, 3, 4, 6] {
            let (value, used, _) = project(&s, id(node), 0, u32::MAX);
            assert!(value.is_none());
            assert_eq!(used, if node == 2 { 2 } else { 1 });
        }
        for body in [id(u32::MAX), ValueId { node: 5, output: 1 }] {
            let (value, used, _) = project(&s, body, 0, u32::MAX);
            assert!(value.is_none());
            assert_eq!(used, 0);
        }
    }

    #[test]
    fn shared_dag_and_unrelated_unknowns() {
        let mut s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 1,
                index: id(0),
            },
            Expr::Read {
                buf: 0,
                index: id(0),
            },
            Expr::Local { depth: 0 },
            binary(BinaryOp::Mul, 1, 1),
            Expr::RealLit {
                real_val: CoreDy { m: -3, e: -1 },
            },
            binary(BinaryOp::Mul, 1, 5),
            binary(BinaryOp::Sub, 6, 5),
        ]);
        for node in 7..47 {
            s.math.nodes.push(binary(BinaryOp::Add, node, node));
        }
        let v = formula(&s, id(47), u32::MAX).unwrap();
        let (limited, used, _) = project(&s, id(47), u32::MAX, u32::MAX);
        assert!(limited.is_none());
        assert_eq!(used, 32);
        assert!(affine::equivalent(
            v,
            Affine {
                scale: CoreDy { m: -3, e: 39 },
                bias: CoreDy { m: 3, e: 39 },
                ..affine::variable(Cell {
                    buffer: 1,
                    index: u32::MAX
                })
            }
        ));
        let x = affine::variable(Cell {
            buffer: 1,
            index: 0,
        });
        assert!(affine::equivalent(
            formula(&s, id(4), 0).unwrap(),
            affine::mul(x, x).unwrap()
        ));
        s.math.nodes.push(binary(BinaryOp::Mul, 4, 1));
        assert!(formula(&s, id(48), 0).is_none());
        assert!(formula(
            &s,
            ValueId {
                node: 47,
                output: 1
            },
            0
        )
        .is_none());
    }

    #[test]
    fn flat_index_bounds_access_and_cell_identity() {
        let s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Sub, 0, 1),
            Expr::Read {
                buf: 0,
                index: id(2),
            },
            Expr::Read {
                buf: 0,
                index: id(0),
            },
            Expr::Read {
                buf: 1,
                index: id(0),
            },
            Expr::Read {
                buf: 2,
                index: id(0),
            },
            binary(BinaryOp::Sub, 3, 4),
            binary(BinaryOp::Add, 4, 5),
            binary(BinaryOp::Add, 4, 0),
            Expr::Read {
                buf: 0,
                index: id(4),
            },
        ]);
        assert_eq!(
            formula(&s, id(3), 7).unwrap().variable,
            Some(Cell {
                buffer: 0,
                index: 6
            })
        );
        assert!(formula(&s, id(3), 0).is_none());
        assert!(formula(&s, id(3), 8).is_none());
        for i in [0, 8] {
            let (value, used, _) = project(&s, id(3), i, 4);
            assert!(value.is_none());
            assert_eq!(used, 4);
        }
        assert!(project(&s, id(6), 1, 2).0.is_none());
        for node in 6..=10 {
            assert!(formula(&s, id(node), 1).is_none());
        }
    }

    #[test]
    fn checked_indices_never_wrap_to_readable_cells() {
        let s = graph(vec![
            Expr::Length { buf: 1, axis: 0 },
            binary(BinaryOp::Mul, 0, 0),
            binary(BinaryOp::Mul, 1, 1),
            Expr::Read {
                buf: 1,
                index: id(2),
            },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Sub, 0, 4),
            Expr::Read {
                buf: 1,
                index: id(5),
            },
        ]);
        assert!(formula(&s, id(3), 0).is_none());
        assert!(project(&s, id(3), 0, 4).0.is_none());
        assert_eq!(
            formula(&s, id(6), 0).unwrap().variable,
            Some(Cell {
                buffer: 1,
                index: u32::MAX
            })
        );
    }
}
