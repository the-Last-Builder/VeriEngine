//! Raw, little-endian vector storage. Geometry follows the frozen buffer,
//! never the type of an instruction that happens to reach the byte address.
use super::*;

pub mod ownership;

verus! {

pub open spec fn supported(d: Storage) -> bool {
    d is F32 || d is Bf16
}

pub open spec fn width(d: Storage) -> nat {
    d.bits() / 8
}

pub open spec fn address(d: Storage, base: int, i: int) -> int
    recommends
        supported(d),
{
    base + (if d is Bf16 {
        2 * i
    } else {
        4 * i
    })
}

pub open spec fn load(d: Storage, mem: Map<int, int>, a: int) -> int
    recommends
        supported(d),
{
    if d is Bf16 {
        spec_load_u16_le(mem, a)
    } else {
        spec_load_u32_le(mem, a)
    }
}

pub open spec fn bytes(d: Storage, word: int) -> Seq<int>
    recommends
        supported(d),
{
    spec_u32_le_bytes(word).take(width(d) as int)
}

pub open spec fn end(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32) -> int {
    address(
        buffer_dtype_at(s, b as int),
        ctx.params_u64[b] as int,
        buffer_shape(s, inp, b as int)[0],
    )
}

pub open spec fn at(s: &OpSpec, ctx: ThreadContext, b: u32, p: Shape) -> int {
    address(buffer_dtype_at(s, b as int), ctx.params_u64[b] as int, p[0])
}

/// Geometry uses mathematical offsets. No wrapping arithmetic can supply
/// the last halfword or word unless its complete span fits the allocation.
pub proof fn lemma_bounds(d: Storage, base: int, n: int, i: int)
    requires
        supported(d),
        0 <= base,
        base % width(d) as int == 0,
        0 <= i < n,
        address(d, base, n) <= 18446744073709551616,
    ensures
        address(d, base, i) == base + width(d) * i,
        base <= address(d, base, i),
        address(d, base, i) % width(d) as int == 0,
        address(d, base, i) + width(d) <= address(d, base, n),
{
    if d is Bf16 {
    } else {
        assert(d is F32);
    }
}

pub proof fn lemma_index(d: Storage, base: int, i: int, a: int)
    requires
        supported(d),
        address(d, base, i) <= a < address(d, base, i) + width(d),
    ensures
        (a - base) / width(d) as int == i,
        (a - base) % width(d) as int == a - address(d, base, i),
{
    let offset = a - base;
    if d is Bf16 {
        assert(offset / 2 == i && offset % 2 == offset - 2 * i);
    } else {
        assert(d is F32);
        assert(offset / 4 == i && offset % 4 == offset - 4 * i);
    }
}

/// Recover a cell from the bytes actually published to the completed
/// memory image. No zero extension of an absent high byte is allowed.
pub proof fn lemma_readback(d: Storage, mem: Map<int, int>, a: int, word: int)
    requires
        supported(d),
        0 <= word < (if d is Bf16 {
            65536int
        } else {
            4294967296int
        }),
        forall|k: int|
            a <= k < a + width(d) ==> #[trigger] mem.dom().contains(k) && mem[k] == bytes(d, word)[k
                - a],
    ensures
        spec_bytes_initialized(mem, a, width(d)),
        load(d, mem, a) == word,
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(mem.dom().contains(a) && mem.dom().contains(a + 1));
    if d is Bf16 {
        assert(word == word % 256 + 256 * (word / 256));
        assert(0 <= word / 256 < 256);
    } else {
        assert(d is F32);
        assert(mem.dom().contains(a + 2) && mem.dom().contains(a + 3));
        assert(spec_store_u32_le(mem, a, word) =~= mem);
        crate::satisfaction::lemma_u32_store_readback(mem, a, word);
    }
}

/// A two-byte store at the end of the address space is valid; treating it
/// as a four-byte cell would either overflow or consume neighboring data.
proof fn last_halfword() {
    let d = Storage::Bf16;
    let base = 18446744073709551612int;
    let a = address(d, base, 1);
    lemma_bounds(d, base, 2, 1);
    assert(a + 2 == 18446744073709551616 && a + 4 > 18446744073709551616);
    let m = Map::<int, int>::empty().insert(base, 0x55).insert(a, 0).insert(a + 1, 0x80);
    assert forall|k: int| a <= k < a + 2 implies #[trigger] m.dom().contains(k) && m[k] == bytes(
        d,
        0x8000,
    )[k - a] by {
        assert(k == a || k == a + 1);
    }
    lemma_readback(d, m, a, 0x8000);
    assert(load(d, m, a) == 0x8000 && load(d, m, a) != 0);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(!spec_bytes_initialized(m, a, 4));
    assert(!spec_bytes_initialized(m, base, 2));
}

} // verus!
