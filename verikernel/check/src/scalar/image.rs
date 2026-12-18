//! The store ledger indexes the current abstract words. An untouched readable
//! cell still denotes the original input, even after stores to other cells.
use super::coverage::*;
use super::float::*;
use verikernel_model::effects::store::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{BufferDecl, OpSpec, Storage};
use vstd::prelude::*;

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
        forall|at: spec_fn(Cell) -> real, bits: int|
            Storage::F32.finite(bits) && Storage::F32.decode(bits) == at(c) && (c.buffer
                < buffers.len() ==> in_range(buffers[c.buffer as int].value_range, at(c)))
                ==> #[trigger] models(x, at, bits, Some(at(c)))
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
            let a = f32_address(ctx, c.buffer, seq![c.index as int]);
            &&& required(s, c)
            &&& spec_bytes_initialized(state.mem, a, 4)
            &&& models(
                f[i],
                old_at(s, inp),
                spec_load_u32_le(state.mem, a),
                ideal_word(state, v, a),
            )
        }
    &&& forall|c: Cell|
        declared(s, c) && readable_buffer(s, c.buffer as int) && !#[trigger] w.contains(c) ==> {
            let p = seq![c.index as int];
            let a = f32_address(ctx, c.buffer, p);
            &&& spec_bytes_initialized(state.mem, a, 4)
            &&& spec_load_u32_le(state.mem, a) == old_bits(inp, c.buffer as int, p)
            &&& ideal_word(state, v, a) == Some(old_at(s, inp)(c))
        }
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
        f32_binding(s, inp, params, ctx, initial),
        static_f32(s),
        pre.mem == initial,
    ensures
        represented(s, inp, ctx, pre, empty_ideal(), Seq::empty(), Seq::empty()),
{
    hide(input_valid);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    assert forall|c: Cell| #[trigger]
        declared(s, c) && readable_buffer(s, c.buffer as int) implies {
        let p = seq![c.index as int];
        let a = f32_address(ctx, c.buffer, p);
        &&& spec_bytes_initialized(pre.mem, a, 4)
        &&& spec_load_u32_le(pre.mem, a) == old_bits(inp, c.buffer as int, p)
        &&& ideal_word(pre, empty_ideal(), a) == Some(old_at(s, inp)(c))
    } by {
        let p = seq![c.index as int];
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        lemma_f32_cell_bounds(s, inp, params, ctx, initial, c.buffer, p);
        let a = f32_address(ctx, c.buffer, p);
        let bits = old_bits(inp, c.buffer as int, p);
        assert(f32_cell(s, inp, c.buffer, p));
        assert(spec_load_u32_le(initial, a) == bits);
        assert(empty_ideal().words.get(a) == None);
        assert(Storage::F32.finite(bits));
        assert(ideal_f32(bits, None) == Some(Storage::F32.decode(bits)));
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
    hide(models);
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
        f32_binding(s, inp, params, ctx, initial),
        declared(s, c),
        readable_buffer(s, c.buffer as int) || w.contains(c),
        value(s.domain.buffers@, w, f, c, x),
    ensures
        ({
            let a = f32_address(ctx, c.buffer, seq![c.index as int]);
            &&& spec_bytes_initialized(pre.mem, a, 4)
            &&& models(x, old_at(s, inp), spec_load_u32_le(pre.mem, a), ideal_word(pre, v, a))
        }),
{
    hide(models);
    hide(ideal_word);
    hide(input_valid);
    if w.contains(c) {
        let i = choose|i: int| 0 <= i < w.len() && i < f.len() && #[trigger] w[i] == c && f[i] == x;
        assert(w[i] == c);
    } else {
        lemma_vector_index(s, inp, c.buffer as int, c.index as int);
        lemma_vector_range(s, inp, c.buffer as int, c.index as int);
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
    source: Option<real>,
)
    requires
        represented(s, inp, ctx, pre, v, w, f),
        f32_binding(s, inp, params, ctx, initial),
        recorded(s, w, c, true, w.push(c)),
        post.mem == spec_store_u32_le(
            pre.mem,
            f32_address(ctx, c.buffer, seq![c.index as int]),
            word,
        ),
        u.words == replace_override(
            v.words,
            f32_address(ctx, c.buffer, seq![c.index as int]),
            source,
        ),
        models(x, old_at(s, inp), word, ideal_f32(word, source)),
    ensures
        represented(s, inp, ctx, post, u, w.push(c), f.push(x)),
{
    hide(f32_binding);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    hide(ideal_word);
    hide(models);
    let p = seq![c.index as int];
    lemma_vector_index(s, inp, c.buffer as int, c.index as int);
    assert(0 <= word < 4294967296) by {
        reveal(models);
        vstd::arithmetic::power2::lemma2_to64();
    }
    lemma_f32_store_frame(s, inp, params, ctx, initial, c.buffer, p, pre.mem, word);
    lemma_f32_ideal_store_frame(
        s,
        inp,
        params,
        ctx,
        initial,
        c.buffer,
        p,
        pre,
        post,
        v,
        u,
        word,
        source,
    );
    let next = w.push(c);
    let values = f.push(x);
    assert forall|i: int| 0 <= i < next.len() implies {
        let d = #[trigger] next[i];
        let a = f32_address(ctx, d.buffer, seq![d.index as int]);
        &&& required(s, d)
        &&& spec_bytes_initialized(post.mem, a, 4)
        &&& models(values[i], old_at(s, inp), spec_load_u32_le(post.mem, a), ideal_word(post, u, a))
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
        ) implies {
        let q = seq![d.index as int];
        let a = f32_address(ctx, d.buffer, q);
        &&& spec_bytes_initialized(post.mem, a, 4)
        &&& spec_load_u32_le(post.mem, a) == old_bits(inp, d.buffer as int, q)
        &&& ideal_word(post, u, a) == Some(old_at(s, inp)(d))
    } by {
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
    fn incomplete_store_cannot_fall_back_to_input() {
        let c = Cell {
            buffer: 0,
            index: 0,
        };
        assert!(lookup(&[], &vec![c], &vec![], c).is_none());
        assert!(lookup(&[], &vec![], &vec![input(c, None)], c).is_none());
    }
}
