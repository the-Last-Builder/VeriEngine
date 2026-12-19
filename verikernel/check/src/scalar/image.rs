//! The store ledger indexes the current abstract words. An untouched readable
//! cell still denotes the original input, even after stores to other cells.
use super::coverage::*;
use super::float::*;
use crate::model_proofs::effects::store::*;
use verikernel_model::effects::element::*;
use verikernel_model::effects::store::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::affine::Cell;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{BufferDecl, OpSpec, Storage};
use vstd::prelude::*;

pub mod coordinate;

verus! {

pub open spec fn value(
    buffers: Seq<BufferDecl>,
    w: Seq<Cell>,
    f: Seq<Float>,
    c: Cell,
    x: Float,
) -> bool {
    if w.contains(c) {
        exists|i: int| 0 <= i < w.len() && i < f.len() && #[trigger] w[i] == c && f[i] == x
    } else {
        forall|old: spec_fn(Cell) -> real, d: Storage, bits: int|
            supported(d) && d.finite(bits) && d.decode(bits) == old(c) && (c.buffer < buffers.len()
                ==> in_range(buffers[c.buffer as int].value_range, old(c))) ==> #[trigger] stored(
                x,
                old,
                d,
                bits,
                Some(Cut::point(old(c))),
            )
    }
}

/// Permission to read an input or observe a written output is separate.
pub fn lookup(buffers: &[BufferDecl], w: &Vec<Cell>, f: &Vec<Float>, c: Cell) -> (res: Option<
    Float,
>)
    ensures
        res is Some <==> w@.len() == f@.len(),
        res is Some ==> value(buffers@, w@, f@, c, res->Some_0),
{
    if w.len() != f.len() {
        return None;
    }
    let mut i = 0;
    while i < w.len()
        invariant
            i <= w.len() == f.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] w@[j] != c,
        decreases w.len() - i,
    {
        let d = w[i];
        if d.buffer == c.buffer && d.index == c.index {
            return Some(f[i]);
        }
        i += 1;
    }
    let range = if (c.buffer as usize) < buffers.len() {
        buffers[c.buffer as usize].value_range
    } else {
        None
    };
    Some(input(c, range))
}

pub open spec fn current(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    state: ThreadState,
    v: IdealValues,
    c: Cell,
    x: Float,
) -> bool {
    let d = buffer_dtype_at(s, c.buffer as int);
    let a = at(s, ctx, c.buffer, seq![c.index as int]);
    &&& spec_bytes_initialized(state.mem, a, width(d))
    &&& stored(x, old_at(s, inp), d, load(d, state.mem, a), ideal_cell(state, v, d, a))
}

pub open spec fn original(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    state: ThreadState,
    v: IdealValues,
    c: Cell,
) -> bool {
    let d = buffer_dtype_at(s, c.buffer as int);
    let p = seq![c.index as int];
    let a = at(s, ctx, c.buffer, p);
    &&& spec_bytes_initialized(state.mem, a, width(d))
    &&& load(d, state.mem, a) == old_bits(inp, c.buffer as int, p)
    &&& ideal_cell(state, v, d, a) == Some(Cut::point(old_at(s, inp)(c)))
}

pub open spec fn represented(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    state: ThreadState,
    v: IdealValues,
    w: Seq<Cell>,
    f: Seq<Float>,
) -> bool {
    &&& w.len() == f.len()
    &&& forall|i: int|
        0 <= i < w.len() ==> {
            let c = #[trigger] w[i];
            &&& required(s, c)
            &&& current(s, inp, ctx, state, v, c, f[i])
        }
    &&& forall|c: Cell|
        declared(s, c) && readable_buffer(s, c.buffer as int) && !#[trigger] w.contains(c)
            ==> original(s, inp, ctx, state, v, c)
}

pub proof fn lemma_empty(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    pre: ThreadState,
)
    requires
        ownership::binding(s, inp, params, ctx, initial),
        static_vectors(s),
        pre.mem == initial,
    ensures
        represented(s, inp, ctx, pre, empty_ideal(), Seq::empty(), Seq::empty()),
{
    hide(input_valid);
    hide(spec_load_u16_le);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    assert forall|c: Cell| #[trigger]
        declared(s, c) && readable_buffer(s, c.buffer as int) implies original(
        s,
        inp,
        ctx,
        pre,
        empty_ideal(),
        c,
    ) by {
        let p = seq![c.index as int];
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
            s,
            inp,
            params,
            ctx,
            initial,
            c.buffer,
            p,
        );
        let d = buffer_dtype_at(s, c.buffer as int);
        let a = at(s, ctx, c.buffer, p);
        let bits = old_bits(inp, c.buffer as int, p);
        assert(f32_cell(s, inp, c.buffer, p));
        assert(load(d, initial, a) == bits);
        assert(empty_ideal().words.get(a) == None);
        assert(d.finite(bits));
        assert(ideal_scalar(d, bits, None) == Some(Cut::point(d.decode(bits))));
    }
}

pub proof fn lemma_frame(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    post: ThreadState,
    u: IdealValues,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        represented(s, inp, ctx, pre, v, w, f),
        post.mem == pre.mem,
        u.words == v.words,
    ensures
        represented(s, inp, ctx, post, u, w, f),
{
    hide(stored);
}

pub proof fn lemma_value(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    w: Seq<Cell>,
    f: Seq<Float>,
    c: Cell,
    x: Float,
)
    requires
        represented(s, inp, ctx, pre, v, w, f),
        ownership::binding(s, inp, params, ctx, initial),
        declared(s, c),
        readable_buffer(s, c.buffer as int) || w.contains(c),
        value(s.domain.buffers@, w, f, c, x),
    ensures
        current(s, inp, ctx, pre, v, c, x),
        protected_location(s, c.buffer as int, seq![c.index as int]) ==> !w.contains(c) && original(
            s,
            inp,
            ctx,
            pre,
            v,
            c,
        ),
{
    hide(stored);
    hide(ideal_cell);
    hide(input_valid);
    if w.contains(c) {
        let i = choose|i: int| 0 <= i < w.len() && i < f.len() && #[trigger] w[i] == c && f[i] == x;
        assert(w[i] == c);
        assert(required(s, c));
    } else {
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        lemma_vector_range(s, inp, c.buffer as int, c.index as int);
        assert(vector_buffer(&s.domain.buffers@[c.buffer as int]));
        assert(original(s, inp, ctx, pre, v, c));
    }
}

pub proof fn lemma_store(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    pre: ThreadState,
    v: IdealValues,
    post: ThreadState,
    u: IdealValues,
    w: Seq<Cell>,
    f: Seq<Float>,
    c: Cell,
    x: Float,
    word: int,
    source: Option<Cut>,
)
    requires
        represented(s, inp, ctx, pre, v, w, f),
        ownership::binding(s, inp, params, ctx, initial),
        recorded(s, w, c, true, w.push(c)),
        ({
            let d = buffer_dtype_at(s, c.buffer as int);
            let a = at(s, ctx, c.buffer, seq![c.index as int]);
            &&& post.mem == write(d, pre.mem, a, word)
            &&& u.words == replace_override(v.words, a, source)
            &&& d is Bf16 ==> source is Some
            &&& stored(x, old_at(s, inp), d, word, ideal_scalar(d, word, source))
        }),
    ensures
        represented(s, inp, ctx, post, u, w.push(c), f.push(x)),
        ({
            let d = buffer_dtype_at(s, c.buffer as int);
            let a = at(s, ctx, c.buffer, seq![c.index as int]);
            &&& spec_bytes_initialized(post.mem, a, width(d))
            &&& load(d, post.mem, a) == word
            &&& ideal_cell(post, u, d, a) == ideal_scalar(d, word, source)
            &&& d is Bf16 ==> ideal_cell(post, u, d, a) == source
        }),
{
    hide(ownership::binding);
    hide(write);
    hide(load);
    hide(spec_bytes_initialized);
    hide(ideal_cell);
    hide(stored);
    let p = seq![c.index as int];
    let dtype = buffer_dtype_at(s, c.buffer as int);
    lemma_vector_index(s, inp, c.buffer as int, c.index as int);
    assert(dtype.finite(word)) by {
        reveal(stored);
    }
    vstd::arithmetic::power2::lemma2_to64();
    lemma_store_frame(s, inp, params, ctx, initial, c.buffer, p, pre, post, v, u, word, source);
    let next = w.push(c);
    let values = f.push(x);
    assert forall|i: int| 0 <= i < next.len() implies {
        let d = #[trigger] next[i];
        &&& required(s, d)
        &&& current(s, inp, ctx, post, u, d, values[i])
    } by {
        let d = next[i];
        if i < w.len() {
            assert(w[i] == d && f[i] == values[i]);
            assert(d != c);
            lemma_vector_index(s, inp, d.buffer as int, d.index as int);
            assert(f32_cell(s, inp, d.buffer, seq![d.index as int]));
        } else {
            assert(d == c && values[i] == x);
        }
    }
    assert forall|d: Cell|
        declared(s, d) && readable_buffer(s, d.buffer as int) && !#[trigger] next.contains(
            d,
        ) implies original(s, inp, ctx, post, u, d) by {
        assert(next[w.len() as int] == c);
        if w.contains(d) {
            let i = choose|i: int| 0 <= i < w.len() && #[trigger] w[i] == d;
            assert(next[i] == d);
        }
        lemma_vector_index(s, inp, d.buffer as int, d.index as int);
        assert(f32_cell(s, inp, d.buffer, seq![d.index as int]));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reload_preserves_source_and_rounding_across_other_stores() {
        let a = Cell {
            buffer: 1,
            index: u32::MAX,
        };
        let b = Cell { buffer: 2, ..a };
        let c = Cell { index: 0, ..a };
        let rounded = fma(
            input(c, None),
            immediate(0x3f800000).unwrap(),
            immediate(0x33800000).unwrap(),
        )
        .unwrap();
        let w = vec![a, b];
        let f = vec![rounded, input(a, None)];
        let reload = lookup(&[], &w, &f, a).unwrap();
        assert_eq!(reload.ideal.variable, Some(c));
        assert_eq!(reload.error, rounded.error);
        assert_eq!(lookup(&[], &w, &f, b).unwrap().ideal.variable, Some(a));
        assert_eq!(lookup(&[], &w, &f, c).unwrap().ideal.variable, Some(c));
    }

    #[test]
    fn adjacent_halfwords_keep_distinct_ideals_in_either_order() {
        use verikernel_model::launch::TargetArch;
        use verimath_check::numerics::affine;
        use verimath_model::opspec::Extent;

        let buffers = [BufferDecl {
            dtype: Storage::Bf16,
            shape: vec![Extent::Const { val: 3 }],
            value_range: None,
            elem_invariant: None,
        }];
        let slot = Cell {
            buffer: 0,
            index: 0,
        };
        let a = Cell { index: 1, ..slot };
        let b = Cell { index: 2, ..slot };
        let tie = immediate(0x3f808000).unwrap();
        let one = immediate(0x3f800000).unwrap();
        let narrow = |x| packed::cast(TargetArch::Sm90a, x).unwrap();
        for (w, f) in [
            (vec![a, b], vec![narrow(tie), narrow(one)]),
            (vec![b, a], vec![narrow(one), narrow(tie)]),
        ] {
            let x = lookup(&buffers, &w, &f, a).unwrap();
            let y = lookup(&buffers, &w, &f, b).unwrap();
            assert!(affine::equivalent(x.ideal, tie.ideal) && x.error.m > 0);
            assert!(affine::equivalent(y.ideal, one.ideal) && y.error.m == 0);
            assert_eq!(
                lookup(&buffers, &w, &f, slot).unwrap().ideal.variable,
                Some(slot)
            );
        }
    }

    #[test]
    fn incomplete_store_cannot_fall_back_to_input() {
        let c = Cell {
            buffer: 0,
            index: 0,
        };
        assert!(lookup(&[], &vec![c], &vec![], c).is_none());
        assert!(lookup(&[], &vec![], &vec![input(c, None)], c).is_none());
    }
}
