//! One store in a running thread. Only the initial image witnesses the binding;
//! the current image may already contain stores to any of the cells.
use super::*;
use crate::effects::element::*;
use crate::ideal::*;
use verimath_model::analysis::Cut;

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
    ownership::lemma_cell_bounds(s, inp, params, ctx, initial, b, p);
    ownership::lemma_cell_bounds(s, inp, params, ctx, initial, c, q);
    let a = at(s, ctx, b, p);
    let t = at(s, ctx, c, q);
    if a < t + width(buffer_dtype_at(s, c as int)) && t < a + width(buffer_dtype_at(s, b as int)) {
        let k = if a < t {
            t
        } else {
            a
        };
        ownership::lemma_unique_owner(s, inp, params, ctx, initial, b, p, c, q, k);
    }
}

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
    hide(ownership::binding);
    ownership::lemma_f32_binding(s, inp, params, ctx, initial);
    lemma_cell_separation(s, inp, params, ctx, initial, b, p, c, q);
    assert(buffer_dtype_at(s, b as int) == Storage::F32);
    assert(buffer_dtype_at(s, c as int) == Storage::F32);
}

/// The memory update in `bf16::spec_store` or `spec_store_global_f32`.
/// `word` is the resolved result, not the pre-conversion register.
pub open spec fn write(d: Storage, m: Map<int, int>, a: int, word: int) -> Map<int, int>
    recommends
        supported(d),
{
    if d is Bf16 {
        m.insert(a, word % 256).insert(a + 1, word / 256)
    } else {
        spec_store_u32_le(m, a, word)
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
    element::lemma_readback(d, after, a, word);
}

/// A disjoint cell retains even a partial set of initialized bytes. Its
/// decoder is relevant only if the entire cell was present.
proof fn lemma_neighbor(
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
    ownership::lemma_cell_bounds(s, inp, params, ctx, initial, b, p);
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
        ownership::lemma_cell_bounds(s, inp, params, ctx, initial, c, q);
        lemma_cell_separation(s, inp, params, ctx, initial, b, p, c, q);
        let t = at(s, ctx, c, q);
        assert(after.words.get(t) == before.words.get(t));
        lemma_neighbor(buffer_dtype_at(s, c as int), t, pre, post, before, after);
    }
}

// Either order gives the same two halfwords at the address-space boundary.
proof fn adjacent_halfwords(m: Map<int, int>, neighbor: int)
    requires
        0 <= neighbor < 65536,
{
    let d = Storage::Bf16;
    let a = 18446744073709551612int;
    let lo = write(d, m, a, neighbor);
    let hi = write(d, m, a + 2, 0x3f80);
    let both = write(d, lo, a + 2, 0x3f80);
    lemma_write(d, m, a, neighbor);
    lemma_write(d, lo, a + 2, 0x3f80);
    assert(both =~= write(d, hi, a, neighbor));
    assert(load(d, both, a) == neighbor);
    assert(load(d, both, a + 2) == 0x3f80);
    assert(both[a + 2] == 0x80 && both[a + 3] == 0x3f);
    assert(byte_unchanged(lo, both, a + 4));
}

// A plain F32 source halfway between adjacent BF16 numbers has no
// register override. Its exact value must nevertheless survive the cast.
proof fn narrowing(ctx: ThreadContext, m: Map<int, int>) {
    hide(crate::hardware::scalar::cvt_rn_bf16_f32);
    reveal(vstd::arithmetic::power::pow);
    assert(crate::hardware::scalar::packed::castable(0x3f808000) && Storage::F32.decode(0x3f808000)
        == 257real / 256real) by (compute);
    let a = 18446744073709551614int;
    let pre = ThreadState {
        rd: seq![Some(a)],
        f: seq![Some(0x3f808000int)],
        ..spec_initial_state_for_counts(0, 1, 0, 1, 1, m)
    };
    let rd = Reg64 { id: 0 };
    let h = Reg16 { id: 0 };
    let f = RegF32 { id: 0 };
    let inst = KernelInst::StGlobalF32AsBf16 { addr_rd: rd, tmp_h: h, val_f: f };
    bf16::lemma_store_choices(ctx, pre, rd, h, f, 0, 0x3f80);
    bf16::lemma_store_effects(ctx, pre, rd, h, f, 0);
    let result = bf16::spec_store(ctx, pre, rd, h, f, 0);
    assert(result is Ok);
    let (post, event) = result->Ok_0;
    let word = event.bytes[0] + 256 * event.bytes[1];
    let d = Storage::Bf16;
    assert(post.mem == write(d, m, a, word));
    lemma_write(d, m, a, word);
    assert(load(d, post.mem, a) == word);
    let transfer = ideal_transfer(inst, pre, empty_ideal());
    assert(transfer is Some);
    assert(ideal_cell(post, transfer->Some_0, d, a) == Some(Cut::point(257real / 256real)));
}

// An adjacent F32 write cannot complete a truncated BF16 input, even if
// the missing high byte would have been zero and an override is present.
proof fn missing_high_byte(v: IdealValues) {
    let m = map![2int => 1int];
    let pre = ThreadState {
        rd: seq![Some(4int)],
        f: seq![Some(0x3f800000int)],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 1, m)
    };
    let result = spec_store_global_f32(pre, Reg64 { id: 0 }, RegF32 { id: 0 });
    assert(result is Ok);
    let post = result->Ok_0;
    assert(post.mem == write(Storage::F32, m, 4, 0x3f800000));
    let u = IdealValues { words: v.words.insert(2, Cut::point(1real)), ..v };
    lemma_write(Storage::F32, m, 4, 0x3f800000);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(!post.mem.dom().contains(3));
    assert(ideal_cell(post, u, Storage::Bf16, 2) == None);
    assert(ideal_cell(post, empty_ideal(), Storage::F32, 4) == Some(
        Cut::point(Storage::F32.decode(0x3f800000)),
    )) by {
        vstd::arithmetic::power2::lemma2_to64();
    }
}

} // verus!
