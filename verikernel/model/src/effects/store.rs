//! One store in a running thread. Only the initial image witnesses the binding;
//! the current image may already contain stores to any of the cells.
use super::*;
use crate::ideal::{ideal_f32, ideal_word, replace_override, IdealValues};
use crate::satisfaction::lemma_u32_store_readback;

verus! {

/// Comparing cell identities suffices for both exact aliasing and byte separation.
pub proof fn lemma_f32_cell_separation(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    b: u32,
    p: Shape,
    c: u32,
    q: Shape,
)
    requires
        f32_binding(s, inp, params, ctx, initial),
        f32_cell(s, inp, b, p),
        f32_cell(s, inp, c, q),
    ensures
        f32_address(ctx, b, p) == f32_address(ctx, c, q) <==> b == c && p == q,
        b != c || p != q ==> {
            let a = f32_address(ctx, b, p);
            let d = f32_address(ctx, c, q);
            a + 4 <= d || d + 4 <= a
        },
{
    hide(f32_binding);
    hide(f32_cell);
    hide(f32_address);
    let a = f32_address(ctx, b, p);
    let d = f32_address(ctx, c, q);
    if a < d + 4 && d < a + 4 {
        lemma_f32_overlap(s, inp, params, ctx, initial, b, p, c, q);
    }
}

/// A store fills its own word, but cannot even fill a hole in a different cell.
pub proof fn lemma_f32_store_frame(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    b: u32,
    p: Shape,
    m: Map<int, int>,
    word: int,
)
    requires
        f32_binding(s, inp, params, ctx, initial),
        f32_cell(s, inp, b, p),
        0 <= word < 4294967296,
    ensures
        ({
            let a = f32_address(ctx, b, p);
            let after = spec_store_u32_le(m, a, word);
            &&& spec_bytes_initialized(after, a, 4)
            &&& spec_load_u32_le(after, a) == word
            &&& forall|c: u32, q: Shape| #[trigger]
                f32_cell(s, inp, c, q) && (b != c || p != q) ==> {
                    let d = f32_address(ctx, c, q);
                    &&& spec_bytes_initialized(after, d, 4) == spec_bytes_initialized(m, d, 4)
                    &&& spec_bytes_initialized(m, d, 4) ==> spec_load_u32_le(after, d)
                        == spec_load_u32_le(m, d)
                }
        }),
{
    hide(f32_binding);
    hide(f32_cell);
    hide(f32_address);
    let a = f32_address(ctx, b, p);
    let after = spec_store_u32_le(m, a, word);
    lemma_u32_store_readback(m, a, word);
    assert forall|c: u32, q: Shape| #[trigger]
        f32_cell(s, inp, c, q) && (b != c || p != q) implies {
        let d = f32_address(ctx, c, q);
        &&& spec_bytes_initialized(after, d, 4) == spec_bytes_initialized(m, d, 4)
        &&& spec_bytes_initialized(m, d, 4) ==> spec_load_u32_le(after, d) == spec_load_u32_le(m, d)
    } by {
        lemma_f32_cell_separation(s, inp, params, ctx, initial, b, p, c, q);
        reveal_with_fuel(spec_bytes_initialized, 5);
    }
}

/// Apply the physical and ideal updates at the same address. A plain source
/// clears a stale override; a real override is visible only with finite bits.
pub proof fn lemma_f32_ideal_store_frame(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    initial: Map<int, int>,
    b: u32,
    p: Shape,
    pre: ThreadState,
    post: ThreadState,
    before: IdealValues,
    after: IdealValues,
    word: int,
    value: Option<real>,
)
    requires
        f32_binding(s, inp, params, ctx, initial),
        f32_cell(s, inp, b, p),
        0 <= word < 4294967296,
        post.mem == spec_store_u32_le(pre.mem, f32_address(ctx, b, p), word),
        after.words == replace_override(before.words, f32_address(ctx, b, p), value),
    ensures
        ideal_word(post, after, f32_address(ctx, b, p)) == ideal_f32(word, value),
        Storage::F32.finite(word) && value is Some ==> ideal_word(
            post,
            after,
            f32_address(ctx, b, p),
        ) == value,
        forall|c: u32, q: Shape| #[trigger]
            f32_cell(s, inp, c, q) && (b != c || p != q) ==> {
                let d = f32_address(ctx, c, q);
                ideal_word(post, after, d) == ideal_word(pre, before, d)
            },
{
    hide(f32_binding);
    hide(f32_cell);
    hide(f32_address);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    lemma_f32_cell_bounds(s, inp, params, ctx, initial, b, p);
    lemma_f32_store_frame(s, inp, params, ctx, initial, b, p, pre.mem, word);
    assert(after.words.get(f32_address(ctx, b, p)) == value);
    assert forall|c: u32, q: Shape| #[trigger]
        f32_cell(s, inp, c, q) && (b != c || p != q) implies {
        let d = f32_address(ctx, c, q);
        ideal_word(post, after, d) == ideal_word(pre, before, d)
    } by {
        lemma_f32_cell_separation(s, inp, params, ctx, initial, b, p, c, q);
        let d = f32_address(ctx, c, q);
        assert(after.words.get(d) == before.words.get(d));
    }
}

} // verus!
