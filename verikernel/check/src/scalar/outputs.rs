//! Compare the final image in buffer order, not store order. Protection
//! removes a store obligation, never a formula or precision obligation.
use super::compare::{self, Mismatch};
use super::coverage::*;
use super::float::Float;
use super::guidance::Guide;
use super::image;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::{domain::*, *};
use verimath_check::numerics::affine::{Affine, Cell};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// A failed comparison locates an obligation, not a counterexample input.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Issue {
    Unsupported,
    Budget { buffer: u32 },
    Mismatch { cell: Cell, mismatch: Mismatch },
}

// The F32 witness search needs a projected formula and proof that every
// remaining output is defined. Mixed images report a diagnostic instead.
#[derive(Copy, Clone)]
pub(super) struct Miss {
    pub(super) output: usize,
    pub(super) cell: Cell,
    pub(super) reference: Affine,
    pub(super) mismatch: Mismatch,
}

impl Miss {
    pub(super) open spec fn projected(self, s: &OpSpec) -> bool {
        &&& static_f32(s)
        &&& self.output < s.math.outputs@.len()
        &&& s.math.outputs@[self.output as int].target == self.cell.buffer
        &&& declared(s, self.cell)
        &&& formula::projects(
            s,
            s.math.outputs@[self.output as int].body,
            self.cell.index,
            self.reference,
        )
    }

    pub(super) fn issue(&self) -> Issue {
        Issue::Mismatch { cell: self.cell, mismatch: self.mismatch }
    }
}

spec fn projection(ledger: Option<(&Vec<Cell>, &Vec<Float>)>) -> Option<(Seq<Cell>, Seq<Float>)> {
    match ledger {
        Some((w, f)) => Some((w@, f@)),
        None => None,
    }
}

spec fn compared(s: &OpSpec, w: Seq<Cell>, f: Seq<Float>, c: Cell, body: ValueId) -> bool {
    exists|x: Float| #[trigger]
        image::value(s.domain.buffers@, w, f, c, x) && compare::proved(s, c, body, x)
}

spec fn checked(s: &OpSpec, data: Option<(Seq<Cell>, Seq<Float>)>, c: Cell, body: ValueId) -> bool {
    &&& out_or_inout_at(s, c.buffer as int) ==> output_def_well_formed(s, c.buffer, &body)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> reference_value_defined(
            buffer_dtype_at(s, c.buffer as int),
            eval_expr(s, &inp, seq![c.index as int], Seq::empty(), &body),
        )
    &&& match data {
        Some((w, f)) => compared(s, w, f, c, body),
        None => true,
    }
}

spec fn all_checked(s: &OpSpec, data: Option<(Seq<Cell>, Seq<Float>)>) -> bool {
    forall|i: int|
        0 <= i < s.math.outputs@.len() ==> {
            let o = #[trigger] s.math.outputs@[i];
            &&& o.target < s.domain.buffers@.len()
            &&& forall|c: Cell|
                c.buffer == o.target && c.index < vector_len(s, o.target as int)
                    ==> #[trigger] checked(s, data, c, o.body)
        }
}

pub closed spec fn verified(s: &OpSpec, w: Seq<Cell>, f: Seq<Float>) -> bool {
    all_checked(s, Some((w, f)))
}

// Charge all extents before interpreting even the first formula. With a
// store ledger, each protected original contributes one additional visit.
fn budget(s: &OpSpec, slots: &[Option<usize>], capacity: usize, by_stores: bool) -> (res: Result<
    VectorDomain,
    Issue,
>)
    ensures
        res is Ok ==> static_vectors(s) && slots.len() == s.domain.buffers@.len(),
        res is Ok ==> (res->Ok_0 is F32) == static_f32(s),
        res is Ok ==> forall|b: int|
            0 <= b < slots.len() ==> match #[trigger] slots@[b] {
                Some(i) => i < s.math.outputs@.len() && s.math.outputs@[i as int].target == b,
                None => true,
            },
{
    if slots.len() != s.domain.buffers.len() || slots.len() != s.effects.null_slot_protected.len() {
        return Err(Issue::Unsupported);
    }
    let domain = vector_domain(s);
    if matches!(domain, VectorDomain::Unsupported) {
        return Err(Issue::Unsupported);
    }
    let mut left = capacity as u64;
    let mut b = 0;
    while b < slots.len()
        invariant
            static_vectors(s),
            b <= slots.len() == s.domain.buffers.len() == s.effects.null_slot_protected.len(),
            forall|j: int|
                0 <= j < b ==> match #[trigger] slots@[j] {
                    Some(i) => i < s.math.outputs@.len() && s.math.outputs@[i as int].target == j,
                    None => true,
                },
        decreases slots.len() - b,
    {
        if let Some(i) = slots[b] {
            if i >= s.math.outputs.len() || s.math.outputs[i].target as usize != b {
                return Err(Issue::Unsupported);
            }
            proof {
                assert(vector_buffer(&s.domain.buffers@[b as int]));
            }
            let Extent::Const { val } = &s.domain.buffers[b].shape[0] else {
                return Err(Issue::Unsupported);
            };
            let count = if by_stores && s.effects.null_slot_protected[b] {
                *val - 1
            } else {
                *val
            };
            if count > left {
                return Err(Issue::Budget { buffer: b as u32 });
            }
            left -= count;
        }
        b += 1;
    }
    Ok(domain)
}

fn check_buffer(
    guide: &mut Guide,
    s: &OpSpec,
    ledger: Option<(&Vec<Cell>, &Vec<Float>)>,
    output: usize,
    diagnose: bool,
    first: &mut Option<Miss>,
) -> (res: Result<(), Issue>)
    requires
        old(guide).sound(s),
        static_vectors(s),
        diagnose ==> static_f32(s),
        output < s.math.outputs@.len(),
        s.math.outputs@[output as int].target < s.domain.buffers@.len(),
        graph_ordered(s.math.nodes@) && (*old(first)) is Some ==> (*old(first))->Some_0.projected(
            s,
        ),
    ensures
        final(guide).sound(s),
        (*old(first)) is Some ==> *final(first) == *old(first),
        graph_ordered(s.math.nodes@) && (*final(first)) is Some ==> (
        *final(first))->Some_0.projected(s),
        res is Ok && graph_ordered(s.math.nodes@) && numerics_well_formed(s) ==> {
            let o = s.math.outputs@[output as int];
            &&& forall|c: Cell|
                c.buffer == o.target && c.index < vector_len(s, o.target as int)
                    ==> #[trigger] checked(s, None, c, o.body)
            &&& (*final(first)) is None ==> forall|c: Cell|
                c.buffer == o.target && c.index < vector_len(s, o.target as int)
                    ==> #[trigger] checked(s, projection(ledger), c, o.body)
        },
{
    let o = &s.math.outputs[output];
    let buffer = o.target;
    let body = o.body;
    proof {
        assert(vector_buffer(&s.domain.buffers@[buffer as int]));
    }
    let Extent::Const { val } = &s.domain.buffers[buffer as usize].shape[0] else {
        return Err(Issue::Unsupported);
    };
    let mut j = 0u64;
    while j < *val
        invariant
            guide.sound(s),
            static_vectors(s),
            diagnose ==> static_f32(s),
            output < s.math.outputs@.len(),
            s.math.outputs@[output as int].target == buffer < s.domain.buffers@.len(),
            s.math.outputs@[output as int].body == body,
            (*old(first)) is Some ==> *first == *old(first),
            graph_ordered(s.math.nodes@) && (*first) is Some ==> (*first)->Some_0.projected(s),
            j <= *val == vector_len(s, buffer as int) <= 4294967296,
            graph_ordered(s.math.nodes@) && numerics_well_formed(s) ==> forall|c: Cell|
                c.buffer == buffer && c.index < j ==> #[trigger] checked(s, None, c, body),
            graph_ordered(s.math.nodes@) && numerics_well_formed(s) && (*first) is None ==> forall|
                c: Cell,
            |
                c.buffer == buffer && c.index < j ==> #[trigger] checked(
                    s,
                    projection(ledger),
                    c,
                    body,
                ),
        decreases *val - j,
    {
        let cell = Cell { buffer, index: j as u32 };
        let comparing = if first.is_none() {
            ledger
        } else {
            None
        };
        if let Some((w, f)) = comparing {
            let Some(x) = image::lookup(&s.domain.buffers, w, f, cell) else {
                return Err(Issue::Unsupported);
            };
            let projected = if matches!(s.numerics.mode, Mode::ExactBitwise) {
                None
            } else {
                guide.reference(s, body, cell.index, Some(x.ideal))
            };
            let result = compare::compare(projected, s, cell, body, x);
            if let Err(mismatch) = result {
                if !diagnose
                    || !matches!(mismatch, Mismatch::IdealMismatch | Mismatch::InsufficientBound) {
                    return Err(Issue::Mismatch { cell, mismatch });
                }
                let Some(reference) = projected else {
                    return Err(Issue::Mismatch { cell, mismatch });
                };
                *first = Some(Miss { output, cell, reference, mismatch });
            }
            proof {
                if result is Ok && graph_ordered(s.math.nodes@) && numerics_well_formed(s) {
                    assert(declared(s, cell));
                    assert(compared(s, w@, f@, cell, body));
                }
            }
        } else if guide.reference(s, body, cell.index, None).is_none() {
            return Err(Issue::Unsupported);
        }
        proof {
            if graph_ordered(s.math.nodes@) && numerics_well_formed(s) {
                assert(vector_buffer(&s.domain.buffers@[buffer as int]));
                assert(checked(s, None, cell, body));
                if (*first) is None {
                    assert(checked(s, projection(ledger), cell, body));
                }
            }
        }
        j += 1;
    }
    Ok(())
}

// Reconstruct the rank-one coordinate shared by the definedness and
// final-image arguments.
proof fn lemma_cell(
    s: &OpSpec,
    inp: &InputState,
    data: Option<(Seq<Cell>, Seq<Float>)>,
    i: int,
    p: Shape,
)
    requires
        static_vectors(s),
        all_checked(s, data),
        0 <= i < s.math.outputs@.len(),
        inside(buffer_shape(s, inp, s.math.outputs@[i].target as int), p),
    ensures
        ({
            let o = s.math.outputs@[i];
            let c = Cell { buffer: o.target, index: p[0] as u32 };
            &&& p == seq![c.index as int]
            &&& checked(s, data, c, o.body)
        }),
{
    let o = s.math.outputs@[i];
    let c = Cell { buffer: o.target, index: p[0] as u32 };
    lemma_vector_shape(s, inp, o.target as int);
    assert(0 <= p[0] < vector_len(s, o.target as int));
    assert(p =~= seq![c.index as int]);
    assert(checked(s, data, c, o.body));
}

proof fn lemma_defined(s: &OpSpec, inp: &InputState, data: Option<(Seq<Cell>, Seq<Float>)>)
    requires
        static_vectors(s),
        all_checked(s, data),
        input_valid(s, inp),
    ensures
        outputs_defined(s, inp),
{
    hide(input_valid);
    hide(compare::proved);
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        let b = o.target as int;
        let sh = buffer_shape(s, inp, b);
        &&& b < s.domain.buffers@.len()
        &&& positive(sh)
        &&& forall|p: Shape| #[trigger]
            inside(sh, p) ==> reference_value_defined(
                s.domain.buffers@[b].dtype,
                eval_expr(s, inp, p, Seq::empty(), &o.body),
            )
    } by {
        let o = s.math.outputs@[i];
        let b = o.target as int;
        lemma_vector_shape(s, inp, b);
        assert forall|p: Shape| #[trigger]
            inside(buffer_shape(s, inp, b), p) implies reference_value_defined(
            s.domain.buffers@[b].dtype,
            eval_expr(s, inp, p, Seq::empty(), &o.body),
        ) by {
            lemma_cell(s, inp, data, i, p);
            assert(vector_buffer(&s.domain.buffers@[b]));
        }
    }
}

proof fn lemma_valid(s: &OpSpec, slots: Seq<Option<usize>>, data: Option<(Seq<Cell>, Seq<Float>)>)
    requires
        indexed(s, slots),
        numerics_well_formed(s),
        static_vectors(s),
        all_checked(s, data),
    ensures
        spec_valid(s),
{
    // Every extent is positive. The first coordinate supplies typing even
    // when that coordinate is protected and no legal input is known yet.
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        output_def_well_formed(s, o.target, &o.body)
    } by {
        let o = s.math.outputs@[i];
        let c = Cell { buffer: o.target, index: 0 };
        assert(vector_buffer(&s.domain.buffers@[o.target as int]));
        assert(checked(s, data, c, o.body));
        assert(out_or_inout_at(s, o.target as int));
    }
    lemma_indexed_math(s, slots);
    lemma_vector_domain(s);
    lemma_vector_nonempty(s);
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        lemma_defined(s, &inp, data);
    }
}

/// Use the inverse output table to select the formula for each buffer.
/// Coverage and the relation to a concrete image are separate obligations.
pub(super) fn check(
    guide: &mut Guide,
    s: &OpSpec,
    slots: &Vec<Option<usize>>,
    w: &Vec<Cell>,
    f: &Vec<Float>,
) -> (res: Result<(), Issue>)
    requires
        old(guide).sound(s),
    ensures
        final(guide).sound(s),
        res is Ok && indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s)
            ==> spec_valid(s) && verified(s, w@, f@),
{
    match walk(guide, s, slots, Some((w, f)), w.len(), false)? {
        None => Ok(()),
        Some(miss) => Err(miss.issue()),
    }
}

/// Only a single-thread F32 return can supply a numerical counterexample candidate.
pub(super) fn check_unit(
    guide: &mut Guide,
    s: &OpSpec,
    slots: &Vec<Option<usize>>,
    w: &Vec<Cell>,
    f: &Vec<Float>,
) -> (res: Result<Option<Miss>, Issue>)
    requires
        old(guide).sound(s),
        indexed(s, slots@),
        numerics_well_formed(s),
        static_vectors(s),
    ensures
        final(guide).sound(s),
        res is Ok ==> spec_valid(s),
        res is Ok ==> match res->Ok_0 {
            Some(miss) => miss.projected(s),
            None => verified(s, w@, f@),
        },
{
    walk(guide, s, slots, Some((w, f)), w.len(), true)
}

/// Prove specification validity independently of candidate results.
/// Capacity counts all writable coordinates, including protected originals.
pub(super) fn valid(
    guide: &mut Guide,
    s: &OpSpec,
    slots: &Vec<Option<usize>>,
    capacity: usize,
) -> (ok: bool)
    requires
        old(guide).sound(s),
    ensures
        final(guide).sound(s),
        ok && indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) ==> spec_valid(s),
{
    walk(guide, s, slots, None, capacity, false).is_ok()
}

fn walk(
    guide: &mut Guide,
    s: &OpSpec,
    slots: &[Option<usize>],
    ledger: Option<(&Vec<Cell>, &Vec<Float>)>,
    capacity: usize,
    diagnose: bool,
) -> (res: Result<Option<Miss>, Issue>)
    requires
        old(guide).sound(s),
    ensures
        final(guide).sound(s),
        res is Ok && indexed(s, slots@) && numerics_well_formed(s) && static_vectors(s) ==> {
            &&& spec_valid(s)
            &&& match res->Ok_0 {
                Some(miss) => miss.projected(s),
                None => all_checked(s, projection(ledger)),
            }
        },
{
    let domain = budget(s, slots, capacity, ledger.is_some())?;
    let diagnose = diagnose && matches!(domain, VectorDomain::F32);
    let mut b = 0;
    let mut first: Option<Miss> = None;
    while b < slots.len()
        invariant
            guide.sound(s),
            static_vectors(s),
            diagnose ==> static_f32(s),
            b <= slots.len() == s.domain.buffers.len(),
            graph_ordered(s.math.nodes@) && first is Some ==> first->Some_0.projected(s),
            forall|j: int|
                0 <= j < slots.len() ==> match #[trigger] slots@[j] {
                    Some(i) => i < s.math.outputs@.len() && s.math.outputs@[i as int].target == j,
                    None => true,
                },
            indexed(s, slots@) && numerics_well_formed(s) ==> forall|i: int|
                0 <= i < s.math.outputs@.len() ==> {
                    let o = #[trigger] s.math.outputs@[i];
                    o.target < b ==> forall|c: Cell|
                        c.buffer == o.target && c.index < vector_len(s, o.target as int)
                            ==> #[trigger] checked(s, None, c, o.body)
                },
            indexed(s, slots@) && numerics_well_formed(s) && first is None ==> forall|i: int|
                0 <= i < s.math.outputs@.len() ==> {
                    let o = #[trigger] s.math.outputs@[i];
                    o.target < b ==> forall|c: Cell|
                        c.buffer == o.target && c.index < vector_len(s, o.target as int)
                            ==> #[trigger] checked(s, projection(ledger), c, o.body)
                },
        decreases slots.len() - b,
    {
        if let Some(i) = slots[b] {
            if let Err(issue) = check_buffer(guide, s, ledger, i, diagnose, &mut first) {
                // An undefined suffix invalidates the witness, not the original diagnostic.
                return Err(
                    match first {
                        Some(miss) => miss.issue(),
                        None => issue,
                    },
                );
            }
        }
        b += 1;
    }
    proof {
        if indexed(s, slots@) && numerics_well_formed(s) {
            assert(all_checked(s, None));
            lemma_valid(s, slots@, None);
            if first is None {
                assert(all_checked(s, projection(ledger)));
            }
        }
    }
    Ok(first)
}

/// The same typed cell supplies the ideal and numeric evidence. A protected
/// InOut zero is readable from the original image rather than a store.
pub proof fn lemma_image(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    state: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        spec_valid(s),
        static_vectors(s),
        verified(s, w, f),
        element::ownership::binding(s, inp, params, ctx, initial),
        covered(s, w),
        image::represented(s, inp, ctx, state, v, w, f),
    ensures
        ideal_image_matches(s, inp, ctx, state, v),
        outputs_numeric_satisfied(
            s,
            inp,
            &element::ownership::image::observation(
                s,
                inp,
                ctx,
                state.mem,
                seq![events],
                Storage::F32,
            ),
        ),
{
    hide(compare::proved);
    hide(image::represented);
    hide(output_value_ok);
    hide(ideal_cell);
    hide(element::load);
    let exec = element::ownership::image::observation(
        s,
        inp,
        ctx,
        state.mem,
        seq![events],
        Storage::F32,
    );
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        let b = o.target as int;
        let d = buffer_dtype_at(s, b);
        &&& b < s.domain.buffers@.len()
        &&& element::supported(d)
        &&& ctx.params_u64.dom().contains(o.target)
        &&& forall|p: Shape| #[trigger]
            inside(buffer_shape(s, inp, b), p) ==> {
                let r = eval_expr(s, inp, p, Seq::empty(), &o.body);
                &&& p.len() == 1
                &&& reference_value_defined(d, r)
                &&& quantity::agrees(r, ideal_cell(state, v, d, element::at(s, ctx, o.target, p)))
                &&& output_value_ok(s, inp, &exec, b, p, &o.body)
            }
    } by {
        let o = s.math.outputs@[i];
        let b = o.target as int;
        let d = buffer_dtype_at(s, b);
        assert(vector_buffer(&s.domain.buffers@[b]));
        assert(output_def_well_formed(s, o.target, &o.body));
        assert forall|p: Shape| #[trigger] inside(buffer_shape(s, inp, b), p) implies {
            let r = eval_expr(s, inp, p, Seq::empty(), &o.body);
            &&& p.len() == 1
            &&& reference_value_defined(d, r)
            &&& quantity::agrees(r, ideal_cell(state, v, d, element::at(s, ctx, o.target, p)))
            &&& output_value_ok(s, inp, &exec, b, p, &o.body)
        } by {
            let c = Cell { buffer: o.target, index: p[0] as u32 };
            lemma_cell(s, inp, Some((w, f)), i, p);
            let x = choose|x: Float| #[trigger]
                image::value(s.domain.buffers@, w, f, c, x) && compare::proved(s, c, o.body, x);
            compare::lemma_defined(s, inp, c, o.body, x);
            assert(declared(s, c)) by {
                reveal(compare::proved);
            }
            if !protected_location(s, b, p) {
                lemma_required(s, inp, w, o.target, p);
            } else {
                assert(s.effects.null_slot_protected@[b]);
                assert(readable_buffer(s, b));
            }
            image::lemma_value(s, inp, params, ctx, initial, state, v, w, f, c, x);
            let a = element::at(s, ctx, o.target, p);
            assert((exec.bits)(o.target, p) == element::load(d, state.mem, a));
            compare::lemma_output(s, inp, c, o.body, x, &exec, ideal_cell(state, v, d, a));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::float::{immediate, input};
    use super::*;
    use verimath_model::CoreDy;

    fn spec() -> OpSpec {
        let zero = CoreDy { m: 0, e: 0 };
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: [2, 3]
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
                access: vec![Access::InOut, Access::Out],
                null_slot_protected: vec![true, false],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 0,
                        index: ValueId { node: 0, output: 0 },
                    },
                    Expr::RealLit { real_val: zero },
                ],
                outputs: vec![
                    OutputDef {
                        target: 1,
                        body: ValueId { node: 2, output: 0 },
                    },
                    OutputDef {
                        target: 0,
                        body: ValueId { node: 1, output: 0 },
                    },
                ],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: zero,
                    rel_tol: zero,
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None, None],
            },
        }
    }

    #[test]
    fn an_indexed_root_spends_only_its_scoped_visits() {
        let mut s = spec();
        let id = |node| ValueId { node, output: 0 };
        s.math.nodes.extend([
            Expr::IntLit { int_val: 1 },
            Expr::At {
                value: id(1),
                extent: 2,
                index: id(3),
            },
        ]);
        let mut guide = Guide::empty();
        let v = guide.reference(&s, id(4), 0, None).unwrap();
        assert_eq!(
            v.variable,
            Some(Cell {
                buffer: 0,
                index: 1
            })
        );
        let work = guide.finish();
        assert_eq!(work.dense_nodes, 0);
        assert_eq!(work.expanded_nodes, 4);
    }

    #[test]
    fn output_order_and_store_order_are_independent() {
        let s = spec();
        let slots = index_outputs(&s).unwrap();
        let w = vec![
            Cell {
                buffer: 1,
                index: 2,
            },
            Cell {
                buffer: 0,
                index: 1,
            },
            Cell {
                buffer: 1,
                index: 0,
            },
            Cell {
                buffer: 1,
                index: 1,
            },
        ];
        let zero = immediate(0).unwrap();
        let mut f = vec![zero, input(w[1], None), zero, zero];
        assert_eq!(check(&mut Guide::empty(), &s, &slots, &w, &f), Ok(()));
        f[0] = immediate(0x3f800000).unwrap();
        assert_eq!(
            check(&mut Guide::empty(), &s, &slots, &w, &f),
            Err(Issue::Mismatch {
                cell: w[0],
                mismatch: Mismatch::IdealMismatch,
            })
        );
    }

    #[test]
    fn protected_only_output_still_needs_its_old_value() {
        let mut s = spec();
        s.domain.buffers[0].shape[0] = Extent::Const { val: 1 };
        s.domain.buffers.pop();
        s.effects.access.pop();
        s.effects.null_slot_protected.pop();
        s.numerics.output_tolerance.pop();
        s.math.outputs.remove(0);
        let slots = index_outputs(&s).unwrap();
        assert_eq!(
            check(&mut Guide::empty(), &s, &slots, &vec![], &vec![]),
            Ok(())
        );
        s.math.outputs[0].body.node = 2;
        assert!(!valid(&mut Guide::empty(), &s, &slots, 0));
        assert!(valid(&mut Guide::empty(), &s, &slots, 1));
        assert_eq!(
            check(&mut Guide::empty(), &s, &slots, &vec![], &vec![]),
            Err(Issue::Mismatch {
                cell: Cell {
                    buffer: 0,
                    index: 0
                },
                mismatch: Mismatch::IdealMismatch,
            })
        );
    }

    #[test]
    fn protected_bf16_origin_needs_a_formula_and_a_numeric_policy() {
        let mut s = spec();
        s.domain.buffers[0].dtype = Storage::Bf16;
        s.domain.buffers[0].shape[0] = Extent::Const { val: 1 };
        s.effects.access[1] = Access::In;
        s.math.outputs.remove(0);
        let slots = index_outputs(&s).unwrap();
        let cell = Cell {
            buffer: 0,
            index: 0,
        };
        let compare = |s: &OpSpec| check(&mut Guide::empty(), s, &slots, &vec![], &vec![]);
        assert!(!valid(&mut Guide::empty(), &s, &slots, 0));
        assert!(valid(&mut Guide::empty(), &s, &slots, 1));
        assert_eq!(compare(&s), Ok(()));
        s.numerics.default_tolerance = None;
        assert_eq!(
            compare(&s),
            Err(Issue::Mismatch {
                cell,
                mismatch: Mismatch::MissingPolicy
            })
        );
        s.numerics.default_tolerance = Some(TolerancePolicy::ExactBits);
        s.numerics.mode = Mode::ExactBitwise;
        // Reading the old zero algebraically does not prove its sign bit.
        assert_eq!(
            compare(&s),
            Err(Issue::Mismatch {
                cell,
                mismatch: Mismatch::ExactBitsUnsupported
            })
        );
    }

    #[test]
    fn mixed_store_cannot_inherit_precision_or_value_from_a_hint() {
        use super::super::float::packed;
        use crate::advice::Plan;
        use verikernel_format::hint::Represents;
        use verikernel_model::ir::RegF32;
        use verikernel_model::launch::TargetArch;

        let mut s = spec();
        s.domain.buffers[1].dtype = Storage::Bf16;
        s.domain.buffers[1].shape[0] = Extent::Const { val: 1 };
        let halfway = immediate(0x3f80_8000).unwrap();
        s.math.nodes[2] = Expr::RealLit {
            real_val: halfway.ideal.bias,
        };
        let slots = index_outputs(&s).unwrap();
        let w = vec![
            Cell {
                buffer: 0,
                index: 1,
            },
            Cell {
                buffer: 1,
                index: 0,
            },
        ];
        let mut f = vec![
            input(w[0], None),
            packed::cast(TargetArch::Sm90, halfway).unwrap(),
        ];
        let row = Represents {
            statement: 0,
            result: RegF32 { id: 0 },
            value: s.math.outputs[0].body,
            index: 0,
        };
        let observed = |s: &OpSpec| {
            let mut g = Guide::new(Plan {
                observations: vec![row],
                issue: None,
            });
            g.observe(s, 0, &vec![], &vec![Some(halfway)]);
            g
        };
        let mut guide = observed(&s);
        for g in [&mut guide, &mut Guide::empty()] {
            assert!(matches!(
                check_unit(g, &s, &slots, &w, &f),
                Err(Issue::Mismatch { cell, mismatch: Mismatch::InsufficientBound }) if cell == w[1]
            ));
        }
        assert_eq!(guide.finish().reused, 1);
        s.numerics.output_tolerance[1] = Some(TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 1, e: -7 },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        });
        assert!(matches!(
            check_unit(&mut observed(&s), &s, &slots, &w, &f),
            Ok(None)
        ));
        assert_eq!(check(&mut Guide::empty(), &s, &slots, &w, &f), Ok(()));
        f[1] = immediate(0).unwrap();
        let mut stale = observed(&s);
        assert!(matches!(
            check_unit(&mut stale, &s, &slots, &w, &f),
            Err(Issue::Mismatch { cell, mismatch: Mismatch::IdealMismatch }) if cell == w[1]
        ));
        assert_eq!(stale.finish().discarded, Some(row));
        // Even a disagreement in the F32 buffer is not an all-F32 witness.
        f[0] = immediate(0).unwrap();
        assert!(matches!(
            check_unit(&mut Guide::empty(), &s, &slots, &w, &f),
            Err(Issue::Mismatch { cell, mismatch: Mismatch::IdealMismatch }) if cell == w[0]
        ));
    }

    #[test]
    fn formula_validity_reaches_the_last_coordinate() {
        let mut s = spec();
        let slots = index_outputs(&s).unwrap();
        assert!(!valid(&mut Guide::empty(), &s, &slots, 4));
        assert!(valid(&mut Guide::empty(), &s, &slots, 5));
        // Use the shorter original InOut as the source of a longer output.
        s.math.outputs[0].body.node = 1;
        assert!(!valid(&mut Guide::empty(), &s, &slots, 5));
    }

    #[test]
    fn charge_all_outputs_before_comparing() {
        let mut s = spec();
        s.domain.buffers[1].shape[0] = Extent::Const { val: 1 << 32 };
        let slots = index_outputs(&s).unwrap();
        let w = vec![Cell {
            buffer: 0,
            index: 1,
        }];
        // Even a mismatch in the first buffer must not start a formula walk.
        let f = vec![immediate(0).unwrap()];
        assert_eq!(
            check(&mut Guide::empty(), &s, &slots, &w, &f),
            Err(Issue::Budget { buffer: 1 })
        );
        assert!(!valid(&mut Guide::empty(), &s, &slots, 5));
    }
}
