//! Decode just the bytes used by the transfer, including pointers at
//! the upper end of the address space.
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub open spec fn word_byte(x: int, d: int) -> int {
    let j = d % 4;
    let w = if d < 4 {
        x
    } else {
        x / 4294967296
    };
    if j == 0 {
        w % 256
    } else if j == 1 {
        (w / 256) % 256
    } else if j == 2 {
        (w / 65536) % 256
    } else {
        (w / 16777216) % 256
    }
}

pub proof fn lemma_bytes(mem: Map<int, int>, a: int, w: nat)
    requires
        0 <= a && a + w <= 18446744073709551616,
        forall|i: int| a <= i < a + w ==> #[trigger] mem.dom().contains(i),
    ensures
        spec_bytes_initialized(mem, a, w),
        spec_first_uninit_byte(mem, a, w) == None,
    decreases w,
{
    if w != 0 {
        lemma_bytes(mem, a + 1, (w - 1) as nat);
    }
}

#[verifier::rlimit(35)]
pub proof fn lemma_low_word(mem: Map<int, int>, a: int, x: int, d: int)
    requires
        a % 8 == 0,
        0 <= a,
        a + 8 <= 18446744073709551616,
        forall|i: int|
            a + d <= i < a + d + 4 ==> mem.dom().contains(i) && #[trigger] mem[i] == word_byte(
                x,
                i - a,
            ),
        0 <= x < 18446744073709551616,
        d == 0 || d == 4,
    ensures
        spec_load_u32_le(mem, a + d) == if d == 0 {
            x % 4294967296
        } else {
            x / 4294967296
        },
        d == 0 ==> spec_mem_bytes_le(mem, a) == spec_u32_le_bytes(x),
{
    let v = if d == 0 {
        x
    } else {
        x / 4294967296
    };
    assert(mem[a + d] == v % 256);
    assert(mem[a + d + 1] == (v / 256) % 256);
    assert(mem[a + d + 2] == (v / 65536) % 256);
    assert(mem[a + d + 3] == (v / 16777216) % 256);
    assert(v == v % 256 + 256 * (v / 256));
    assert(v / 256 == (v / 256) % 256 + 256 * (v / 65536));
    assert(v / 65536 == (v / 65536) % 256 + 256 * (v / 16777216));
    assert(v / 16777216 == (v / 16777216) % 256 + 256 * (v / 4294967296));
    if d == 0 {
        assert(spec_mem_bytes_le(mem, a) =~= spec_u32_le_bytes(x));
    }
}

} // verus!
