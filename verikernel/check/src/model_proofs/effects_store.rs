//! Verified proof lemmas for `effects::store` declarative specifications.
use verikernel_model::effects::element::*;
use verikernel_model::effects::store::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::operational::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Comparing cell identities suffices for both exact aliasing and byte separation.
pub proof fn lemma_cell_separation(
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
        ownership::binding(s, inp, params, ctx, initial),
        f32_cell(s, inp, b, p),
        f32_cell(s, inp, c, q),
    ensures
        at(s, ctx, b, p) == at(s, ctx, c, q) <==> b == c && p == q,
        b != c || p != q ==> {
            let a = at(s, ctx, b, p);
            let t = at(s, ctx, c, q);
            a + width(buffer_dtype_at(s, b as int)) <= t || t + width(buffer_dtype_at(s, c as int))
                <= a
        },
{
    hide(ownership::binding);
    hide(f32_cell);
    hide(at);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        initial,
        b,
        p,
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        initial,
        c,
        q,
    );
    let a = at(s, ctx, b, p);
    let t = at(s, ctx, c, q);
    if a < t + width(buffer_dtype_at(s, c as int)) && t < a + width(buffer_dtype_at(s, b as int)) {
        let k = if a < t {
            t
        } else {
            a
        };
        crate::model_proofs::effects_ownership::ownership::lemma_unique_owner(
            s,
            inp,
            params,
            ctx,
            initial,
            b,
            p,
            c,
            q,
            k,
        );
    }
}

pub proof fn lemma_write(d: Storage, m: Map<int, int>, a: int, word: int)
    requires
        supported(d),
        0 <= word < (if d is Bf16 {
            65536int
        } else {
            4294967296int
        }),
    ensures
        ({
            let after = write(d, m, a, word);
            &&& spec_bytes_initialized(after, a, width(d))
            &&& load(d, after, a) == word
            &&& forall|k: int| k < a || a + width(d) <= k ==> #[trigger] byte_unchanged(m, after, k)
        }),
{
    let after = write(d, m, a, word);
    assert forall|k: int| a <= k < a + width(d) implies #[trigger] after.dom().contains(k)
        && after[k] == element::bytes(d, word)[k - a] by {
        if d is Bf16 {
            assert(k == a || k == a + 1);
            assert(0 <= word / 256 < 256);
        } else {
            assert(k == a || k == a + 1 || k == a + 2 || k == a + 3);
        }
    }
    crate::model_proofs::effects_ownership::element::lemma_readback(d, after, a, word);
}

/// A disjoint cell retains even a partial set of initialized bytes. Its
/// decoder is relevant only if the entire cell was present.
pub(crate) proof fn lemma_neighbor(
    d: Storage,
    a: int,
    before: ThreadState,
    after: ThreadState,
    v: IdealValues,
    u: IdealValues,
)
    requires
        supported(d),
        forall|k: int|
            a <= k < a + width(d) ==> #[trigger] byte_unchanged(before.mem, after.mem, k),
        u.words.get(a) == v.words.get(a),
    ensures
        spec_bytes_initialized(after.mem, a, width(d)) == spec_bytes_initialized(
            before.mem,
            a,
            width(d),
        ),
        spec_bytes_initialized(before.mem, a, width(d)) ==> load(d, after.mem, a) == load(
            d,
            before.mem,
            a,
        ),
        ideal_cell(after, u, d, a) == ideal_cell(before, v, d, a),
{
    hide(ideal_scalar);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(before.mem, after.mem, a));
    assert(byte_unchanged(before.mem, after.mem, a + 1));
    if d is F32 {
        assert(byte_unchanged(before.mem, after.mem, a + 2));
        assert(byte_unchanged(before.mem, after.mem, a + 3));
    }
}

/// Apply the physical and ideal updates at the same address. A plain F32
/// copy clears stale provenance; a narrowing store keeps its exact source.
pub proof fn lemma_store_frame(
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
    value: Option<Cut>,
)
    requires
        ownership::binding(s, inp, params, ctx, initial),
        f32_cell(s, inp, b, p),
        0 <= word < (if buffer_dtype_at(s, b as int) is Bf16 {
            65536int
        } else {
            4294967296int
        }),
        post.mem == write(buffer_dtype_at(s, b as int), pre.mem, at(s, ctx, b, p), word),
        after.words == replace_override(before.words, at(s, ctx, b, p), value),
    ensures
        ({
            let d = buffer_dtype_at(s, b as int);
            let a = at(s, ctx, b, p);
            &&& spec_bytes_initialized(post.mem, a, width(d))
            &&& load(d, post.mem, a) == word
            &&& ideal_cell(post, after, d, a) == ideal_scalar(d, word, value)
            &&& d.finite(word) && value is Some ==> ideal_cell(post, after, d, a) == value
        }),
        forall|c: u32, q: Shape| #[trigger]
            f32_cell(s, inp, c, q) && (b != c || p != q) ==> {
                let d = buffer_dtype_at(s, c as int);
                let a = at(s, ctx, c, q);
                &&& spec_bytes_initialized(post.mem, a, width(d)) == spec_bytes_initialized(
                    pre.mem,
                    a,
                    width(d),
                )
                &&& spec_bytes_initialized(pre.mem, a, width(d)) ==> load(d, post.mem, a) == load(
                    d,
                    pre.mem,
                    a,
                )
                &&& ideal_cell(post, after, d, a) == ideal_cell(pre, before, d, a)
            },
{
    hide(ownership::binding);
    hide(f32_cell);
    hide(at);
    hide(write);
    hide(spec_load_u16_le);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    let a = at(s, ctx, b, p);
    let d = buffer_dtype_at(s, b as int);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        initial,
        b,
        p,
    );
    lemma_write(d, pre.mem, a, word);
    assert(after.words.get(a) == value);
    assert forall|c: u32, q: Shape| #[trigger]
        f32_cell(s, inp, c, q) && (b != c || p != q) implies {
        let e = buffer_dtype_at(s, c as int);
        let t = at(s, ctx, c, q);
        &&& spec_bytes_initialized(post.mem, t, width(e)) == spec_bytes_initialized(
            pre.mem,
            t,
            width(e),
        )
        &&& spec_bytes_initialized(pre.mem, t, width(e)) ==> load(e, post.mem, t) == load(
            e,
            pre.mem,
            t,
        )
        &&& ideal_cell(post, after, e, t) == ideal_cell(pre, before, e, t)
    } by {
        crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
            s,
            inp,
            params,
            ctx,
            initial,
            c,
            q,
        );
        lemma_cell_separation(s, inp, params, ctx, initial, b, p, c, q);
        let t = at(s, ctx, c, q);
        assert(after.words.get(t) == before.words.get(t));
        lemma_neighbor(buffer_dtype_at(s, c as int), t, pre, post, before, after);
    }
}

} // verus!
