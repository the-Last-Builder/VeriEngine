//! Lift a non-swizzled descriptor into the same placed shared bytes as stmatrix.
//! Only the matrix start is encoded modulo 2^18. Neither the footprint nor
//! its bounds are reduced modulo that field width.
use super::*;
use crate::warp::descriptor::*;
use crate::warp::matrix::SharedRange;
use vstd::prelude::*;

verus! {

/// Replace only the low 14 units of a relative descriptor. This is the wire
/// value obtained by encoding the actual symbol address plus the start offset.
pub open spec fn placed_word(base: u32, relative: int) -> int {
    relative - relative % 16384 + ((base + 16 * (relative % 16384)) % 262144) / 16
}

pub ghost struct Start {
    pub id: u32,
    pub range: SharedRange,
    pub byte: int,
}

pub open spec fn matches_start(l: &CoreLaunch, p: Placement, d: Descriptor, s: Start) -> bool {
    &&& binding(l, p, s.id) == Some(s.range)
    &&& s.byte % 16 == 0 && s.range.base <= s.byte && s.byte + 16 <= s.range.base + s.range.bytes
    &&& s.byte % 262144 == d.start
}

proof fn in_window(l: &CoreLaunch, p: Placement, d: Descriptor, s: Start)
    requires
        matches_start(l, p, d, s),
    ensures
        p.origin <= s.byte < p.origin + 262144,
{
    let i = lemma_bound_region(l, p, s.id, s.range);
    lemma_binding(l, p, i);
    match l.target_arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

/// The CTA fits in less than one descriptor period, even when its absolute
/// origin is high and two neighboring addresses straddle a period boundary.
pub proof fn lemma_start_unique(l: &CoreLaunch, p: Placement, d: Descriptor, s: Start, t: Start)
    requires
        matches_start(l, p, d, s),
        matches_start(l, p, d, t),
    ensures
        s == t,
{
    in_window(l, p, d, s);
    in_window(l, p, d, t);
    assert(s.byte == t.byte);
    super::matrix::lemma_unique(l, p, s.id, t.id, s.range, t.range, s.byte);
}

/// Interpret the actual descriptor independently of a proposed relative key.
pub open spec fn resolve(
    l: &CoreLaunch,
    p: Placement,
    word: int,
    rows: int,
    line: int,
    k: int,
) -> Option<int> {
    if let Some(d) = decode(word) {
        if coordinate(rows, line, k) && (exists|s: Start| matches_start(l, p, d, s)) {
            let s = choose|s: Start| matches_start(l, p, d, s);
            let a = s.byte + (row_address(d, line, k) - d.start);
            if s.byte <= a && a + 16 <= s.range.base + s.range.bytes {
                Some(a)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    }
}

proof fn lemma_relocate(r: SharedRange, relative: int, d: Descriptor)
    requires
        r.base % 16 == 0,
        decode(relative) == Some(d),
    ensures
        ({
            let x = Descriptor { start: ((r.base + d.start) % 262144) as u32, ..d };
            &&& decode(placed_word(r.base, relative)) == Some(x)
            &&& x.start == (r.base + d.start) % 262144
        }),
{
    lemma_decode(relative, d);
    let x = Descriptor { start: ((r.base + d.start) % 262144) as u32, ..d };
    assert(legal(x));
    assert(d.start == 16 * (relative % 16384));
    assert(encode(x) == placed_word(r.base, relative));
    lemma_encode(x);
}

/// Each accepted relative row resolves to its actual binding plus that offset,
/// even when declarations are reordered or padding changes.
pub proof fn lemma_resolve(
    l: &CoreLaunch,
    p: Placement,
    id: u32,
    r: SharedRange,
    relative: int,
    rows: int,
    line: int,
    k: int,
    off: int,
)
    requires
        binding(l, p, id) == Some(r),
        row(relative, SharedRange { base: 0, bytes: r.bytes }, rows, line, k) == Some(off),
    ensures
        resolve(l, p, placed_word(r.base, relative), rows, line, k) == Some(r.base + off),
        (r.base + off) % 16 == 0,
        r.base <= r.base + off && r.base + off + 16 <= r.base + r.bytes <= 4294967296,
{
    lemma_bound_region(l, p, id, r);
    lemma_row(relative, SharedRange { base: 0, bytes: r.bytes }, rows, line, k, off);
    let d = decode(relative)->Some_0;
    lemma_relocate(r, relative, d);
    let actual = decode(placed_word(r.base, relative))->Some_0;
    let s = Start { id, range: r, byte: r.base + d.start };
    assert(matches_start(l, p, actual, s));
    let t = choose|t: Start| matches_start(l, p, actual, t);
    lemma_start_unique(l, p, actual, s, t);
    assert(row_address(actual, line, k) - actual.start == off - d.start);
}

// Crossing a period changes only the start field. Resolving a high base
// does not carry into the leading offset or truncate a physical row address.
proof fn field_controls()
    ensures
        placed_word(262128, 0x001000080001) == 0x001000080000,
        placed_word(0xfffff800, 0x001000080000) == 0x001000083f80,
        placed_word(0x40000, 0x001000080004) == placed_word(0, 0x001000080004),
{
}

} // verus!
