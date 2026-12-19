//! Join two weight applications and a strict value read by logical position,
//! before comparing numbers. The source map is independent of the node IDs.
use super::*;

mod controls;
pub mod grouped;

verus! {

/// Sample i comes from producer base + i. The caller supplies the intended
/// flat value position for that producer, including any grouping and component.
pub ghost struct Sources {
    pub base: int,
    pub extent: u64,
    pub buffer: u32,
    pub length: u64,
    pub position: spec_fn(int) -> int,
}

impl Sources {
    pub open spec fn vector(self, e: Environment) -> bool {
        let b = self.buffer as int;
        let tensor = (e.input.tensors)(self.buffer);
        &&& b < e.op.domain.buffers@.len()
        &&& readable_buffer(&e.op, b)
        &&& !buffer_dtype_at(&e.op, b).integer()
        &&& self.length > 0
        &&& semantics::buffer_shape(&e.op, &e.input, b) == seq![self.length as int]
        &&& tensor.defined && tensor.dims == seq![self.length as int]
    }

    pub open spec fn slot(self, e: Environment, k: int, x: Cut) -> bool {
        let b = self.buffer as int;
        let dtype = buffer_dtype_at(&e.op, b);
        let bits = semantics::old_bits(&e.input, b, seq![k]);
        &&& 0 <= k < self.length
        &&& dtype.finite(bits)
        &&& x == Cut::point(dtype.decode(bits))
    }
}

/// Only the producer is shared. Neither the At nodes nor their index
/// expressions need to have the same ID in the two steps.
pub ghost struct Applications {
    pub sums: Sums,
    pub mass_index: ValueId,
    pub weight_index: ValueId,
    pub choice: ValueId,
    pub mask: ValueId,
    pub zero: ValueId,
    pub exp: ValueId,
    pub score: ValueId,
    pub value_index: ValueId,
    pub read: ValueId,
    pub coord: ValueId,
}

impl Applications {
    pub open spec fn shape(self, nodes: Seq<Expr>, src: Sources) -> bool {
        &&& self.sums.shape(nodes)
        &&& node_at(nodes, self.sums.mass.term) == Some(
            Expr::At { value: self.choice, extent: src.extent, index: self.mass_index },
        )
        &&& node_at(nodes, self.sums.weight) == Some(
            Expr::At { value: self.choice, extent: src.extent, index: self.weight_index },
        )
        &&& node_at(nodes, self.choice) == Some(
            Expr::If { cond: self.mask, then_expr: self.zero, else_expr: self.exp },
        )
        &&& node_at(nodes, self.exp) == Some(
            Expr::Unary { unary_op: UnaryOp::Exp, arg: self.score },
        )
        &&& node_at(nodes, self.sums.value) == Some(
            Expr::At { value: self.read, extent: src.length, index: self.value_index },
        )
        &&& node_at(nodes, self.read) == Some(Expr::Read { buf: src.buffer, index: self.coord })
        &&& node_at(nodes, self.coord) == Some(Expr::Coord { axis: 0 })
    }

    pub open spec fn operands(
        self,
        e: Environment,
        src: Sources,
        xs: Samples,
        i: int,
        acc: Value,
    ) -> bool {
        let frame = seq![Value::Int(i), acc] + e.locals;
        let j = src.base + i;
        let producer = Environment { coords: seq![j], ..e };
        &&& e.at(frame, self.mass_index) == Value::Int(j)
        &&& e.at(frame, self.weight_index) == Value::Int(j)
        &&& producer.at(frame, self.mask) == Value::Bool(!xs.active[i])
        &&& !xs.active[i] ==> producer.at(frame, self.zero) == Value::Real(exact(0real))
        &&& xs.active[i] ==> denotes(producer.at(frame, self.score), xs.scores[i])
        &&& e.at(frame, self.value_index) == Value::Int((src.position)(j))
    }

    pub open spec fn indexed(
        self,
        e: Environment,
        src: Sources,
        xs: Samples,
        lo: int,
        hi: int,
    ) -> bool {
        &&& self.shape(e.nodes, src)
        &&& src.vector(e)
        &&& xs.wf()
        &&& 0 <= lo <= hi <= xs.active.len()
        &&& forall|i: int|
            lo <= i < hi ==> {
                &&& 0 <= src.base + i < src.extent
                &&& #[trigger] src.slot(e, (src.position)(src.base + i), xs.values[i])
            }
        &&& forall|i: int, acc: Value|
            lo <= i < hi && value_valid(acc) ==> #[trigger] self.operands(e, src, xs, i, acc)
    }
}

proof fn value_at(e: Environment, a: Applications, src: Sources, frame: Seq<Value>, k: int, x: Cut)
    requires
        a.shape(e.nodes, src),
        src.vector(e),
        src.slot(e, k, x),
        e.at(frame, a.value_index) == Value::Int(k),
    ensures
        denotes(e.at(frame, a.sums.value), x),
        Quantity::read(e.at(frame, a.sums.value)) == Some(Quantity::exact(x)),
{
    let b = src.buffer as int;
    let sh = semantics::buffer_shape(&e.op, &e.input, b);
    let p = seq![k];
    assert(positive(sh) && inside(sh, p));
    assert(size(sh.skip(1)) == 1);
    assert(size(sh) == src.length);
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, src.length as nat);
    assert(coord(sh, k)[0] == k);
    assert(coord(sh, k) =~= p);
    let reader = Environment { coords: p, ..e };
    let y = buffer_dtype_at(&e.op, b).decode(semantics::old_bits(&e.input, b, p));
    assert(reader.at(frame, a.coord) == Value::Int(k));
    assert(reader.at(frame, a.read) == Value::Real(exact(y)));
    assert(e.at(frame, a.sums.value) == reader.at(frame, a.read));
    lemma_point(y);
    quotient::lemma_abs_point(y);
    valid_weight(e.at(frame, a.sums.value), x);
}

/// Both applications have the very same evaluator result, not just equal
/// ideals. Their exact quantities are independent of the valid accumulator.
pub proof fn lemma_leaves(
    e: Environment,
    a: Applications,
    src: Sources,
    xs: Samples,
    i: int,
    acc: Value,
)
    requires
        a.shape(e.nodes, src),
        src.vector(e),
        xs.wf(),
        0 <= i < xs.active.len(),
        0 <= src.base + i < src.extent,
        src.slot(e, (src.position)(src.base + i), xs.values[i]),
        a.operands(e, src, xs, i, acc),
    ensures
        a.sums.leaves(e, xs, i, acc),
        ({
            let frame = seq![Value::Int(i), acc] + e.locals;
            let m = e.at(frame, a.sums.mass.term);
            let w = e.at(frame, a.sums.weight);
            let mass = xs.term(i, Cut::point(0real)).mass;
            &&& m == w
            &&& denotes(m, mass) && denotes(w, mass)
            &&& mass.above(0real) == xs.active[i]
            &&& Quantity::read(e.at(frame, a.sums.value)) == Some(Quantity::exact(xs.values[i]))
        }),
{
    let frame = seq![Value::Int(i), acc] + e.locals;
    let j = src.base + i;
    lemma_masked_weight(
        e,
        frame,
        xs,
        i,
        a.sums.mass.term,
        a.mass_index,
        src.extent,
        j,
        a.choice,
        a.mask,
        a.zero,
        a.exp,
        a.score,
    );
    lemma_masked_weight(
        e,
        frame,
        xs,
        i,
        a.sums.weight,
        a.weight_index,
        src.extent,
        j,
        a.choice,
        a.mask,
        a.zero,
        a.exp,
        a.score,
    );
    let producer = Environment { coords: seq![j], ..e };
    assert(e.at(frame, a.sums.mass.term) == producer.at(frame, a.choice));
    assert(e.at(frame, a.sums.weight) == producer.at(frame, a.choice));
    value_at(e, a, src, frame, (src.position)(j), xs.values[i]);
}

pub proof fn lemma_paired(
    e: Environment,
    a: Applications,
    src: Sources,
    xs: Samples,
    lo: int,
    hi: int,
)
    requires
        a.indexed(e, src, xs, lo, hi),
    ensures
        a.sums.paired(e, xs, lo, hi),
{
    assert forall|i: int, acc: Value|
        lo <= i < hi && value_valid(acc) implies #[trigger] a.sums.leaves(e, xs, i, acc) by {
        assert(src.slot(e, (src.position)(src.base + i), xs.values[i]));
        lemma_leaves(e, a, src, xs, i, acc);
    }
}

pub proof fn lemma_indexed_quotient(
    e: Environment,
    a: Applications,
    src: Sources,
    xs: Samples,
    lo: int,
    hi: int,
    mass: ValueId,
    numerator: ValueId,
    root: ValueId,
    shift: Cut,
)
    requires
        a.indexed(e, src, xs, lo, hi),
        shift.wf(),
        e.seeded(mass, a.sums.mass.step, lo, hi),
        e.seeded(numerator, a.sums.numerator.step, lo, hi),
        node_at(e.nodes, root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: numerator, rhs: mass },
        ),
    ensures
        a.sums.paired(e, xs, lo, hi),
        ({
            let m = e.at(e.locals, mass);
            let n = e.at(e.locals, numerator);
            let v = e.at(e.locals, root);
            let p = xs.fold(lo, hi, Cut::point(0real));
            let shifted = xs.fold(lo, hi, shift);
            &&& denotes(m, p.mass) && denotes(n, p.numerator)
            &&& v == eval_binary(BinaryOp::Div, n, m)
            &&& p.mass.above(0real) == xs.has_active(lo, hi)
            &&& value_valid(v) == xs.has_active(lo, hi)
            &&& !xs.has_active(lo, hi) ==> v == Value::Invalid && shifted.normalized() == None
            &&& xs.has_active(lo, hi) ==> {
                &&& denotes(v, p.numerator.div(p.mass))
                &&& shifted.normalized() == Some(Quantity::read(v)->Some_0.x)
                &&& Quantity::read(v)->Some_0.mag == Quantity::read(n)->Some_0.mag.div(p.mass.abs())
            }
        }),
{
    lemma_paired(e, a, src, xs, lo, hi);
    lemma_quotient(e, a.sums, xs, lo, hi, mass, numerator, root, shift);
}

} // verus!
