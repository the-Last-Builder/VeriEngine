//! Resolve one 16-byte K-major BF16 row. `row` and `register_row` use absolute
//! addresses. `bind` selects the current symbol and its extent for every
//! placement. No lookup establishes initialization or visibility.
use super::*;
use verikernel_model::launch::placement::descriptor as placed;
use verikernel_model::warp::descriptor::{self as model, Descriptor};
use verikernel_model::warp::matrix::SharedRange;

verus! {

/// Extract three 14-bit counts of 16 bytes. Exact reconstruction rules out
/// reserved bits, nonzero base offsets, and all swizzled encodings.
pub fn decode(word: u64) -> (out: Option<Descriptor>)
    ensures
        out == model::decode(word as int),
{
    let start = word % 16384;
    let leading = (word / 65536) % 16384;
    let stride = (word / 4294967296) % 16384;
    if leading == 0 || stride == 0 || word != start + 65536 * leading + 4294967296 * stride {
        return None;
    }
    Some(
        Descriptor {
            start: (16 * start) as u32,
            leading: (16 * leading) as u32,
            stride: (16 * stride) as u32,
        },
    )
}

/// Use `rows = 64` for A or the instruction's N for B. Select the 16-byte
/// row containing K index `k`, not the address of a single BF16 element.
pub fn row(word: u64, base: u32, bytes: u32, rows: u32, line: u32, k: u32) -> (out: Option<u32>)
    ensures
        ({
            let range = SharedRange { base, bytes: bytes as nat };
            model::row(word as int, range, rows as int, line as int, k as int) == match out {
                Some(a) => Some(a as int),
                None => None,
            }
        }),
        out is Some ==> base <= out->Some_0 && out->Some_0 % 16 == 0 && out->Some_0 + 16 <= base
            + bytes <= 262144,
{
    let d = decode(word)?;
    let end = base as u64 + bytes as u64;
    if end > 262144 || base % 16 != 0 || base > d.start || rows > 256 || rows % 8 != 0 || line
        >= rows || k >= 16 {
        return None;
    }
    let group = line / 8;
    let column = k / 8;
    assert(group * d.stride <= 31 * 262143 && column * d.leading <= 262143) by (nonlinear_arith)
        requires
            group <= 31,
            column <= 1,
            d.stride < 262144,
            d.leading < 262144,
    ;
    let a = d.start + 16 * (line % 8) + group * d.stride + column * d.leading;
    if a as u64 + 16 > end {
        return None;
    }
    proof {
        let range = SharedRange { base, bytes: bytes as nat };
        crate::model_proofs::warp_descriptor::descriptor::lemma_row(
            word as int,
            range,
            rows as int,
            line as int,
            k as int,
            a as int,
        );
    }
    Some(a)
}

/// A relative word retains the symbol displacement in its start field. An
/// accepted offset denotes an entire row of the same declaration for every
/// placement, not just for one chosen origin. Interpret a fetched word with
/// this result only after proving it equals `placed_word` for that binding.
pub fn relative_row(relative: u64, bytes: u32, rows: u32, line: u32, k: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> out->Some_0 % 16 == 0 && out->Some_0 + 16 <= bytes,
        out is Some ==> forall|l: &CoreLaunch, p: placement::Placement, id: u32|
            (#[trigger] placement::binding(l, p, id)) is Some && placement::binding(
                l,
                p,
                id,
            )->Some_0.bytes == bytes ==> {
                let r = placement::binding(l, p, id)->Some_0;
                let word = placed::placed_word(r.base, relative as int);
                &&& placed::resolve(l, p, word, rows as int, line as int, k as int) == Some(
                    r.base + out->Some_0,
                )
                &&& r.base + out->Some_0 + 16 <= 4294967296
            },
{
    let off = row(relative, 0, bytes, rows, line, k)?;
    proof {
        assert forall|l: &CoreLaunch, p: placement::Placement, id: u32|
            (#[trigger] placement::binding(l, p, id)) is Some && placement::binding(
                l,
                p,
                id,
            )->Some_0.bytes == bytes implies {
            let r = placement::binding(l, p, id)->Some_0;
            let word = placed::placed_word(r.base, relative as int);
            &&& placed::resolve(l, p, word, rows as int, line as int, k as int) == Some(
                r.base + off,
            )
            &&& r.base + off + 16 <= 4294967296
        } by {
            let r = placement::binding(l, p, id)->Some_0;
            crate::model_proofs::launch_placement::descriptor::lemma_resolve(
                l,
                p,
                id,
                r,
                relative as int,
                rows as int,
                line as int,
                k as int,
                off as int,
            );
        }
    }
    Some(off)
}

/// Keep both the symbol and the entire relative word for group comparison.
pub(in crate::scalar) closed spec fn symbol(bank: &AddrBank, reg: Reg64) -> Option<(u32, u64)> {
    let i = reg.id as int;
    if i < bank.rd@.len() {
        match bank.rd@[i] {
            Some(Wide::Descriptor { region, relative }) => Some((region, relative)),
            _ => None,
        }
    } else {
        None
    }
}

pub(in crate::scalar) fn current(bank: &AddrBank, reg: Reg64) -> (out: Option<(u32, u64)>)
    ensures
        out == symbol(bank, reg),
{
    if reg.id as usize >= bank.rd.len() {
        return None;
    }
    let Wide::Descriptor { region, relative } = bank.rd[reg.id as usize]? else { return None };
    Some((region, relative))
}

pub(in crate::scalar) proof fn lemma_current(
    s: &OpSpec,
    l: &CoreLaunch,
    p: placement::Placement,
    bank: &AddrBank,
    ctx: ThreadContext,
    t: ThreadState,
    reg: Reg64,
)
    requires
        super::placed(s, l, p, bank, ctx, t),
        symbol(bank, reg) is Some,
    ensures
        ({
            let (region, relative) = symbol(bank, reg)->Some_0;
            let r = placement::binding(l, p, region);
            &&& r is Some
            &&& spec_current_rd(t, reg) == Ok(placed::placed_word(r->Some_0.base, relative as int))
        }),
{
}

/// Only scalar fields survive erasure. Row resolution cannot inspect the
/// declaration table or re-read a register.
pub(in crate::scalar) struct Bound {
    region: u32,
    relative: u64,
    bytes: u32,
    rows: u32,
}

impl Bound {
    pub(in crate::scalar) closed spec fn matches_operand(
        &self,
        l: &CoreLaunch,
        bank: &AddrBank,
        reg: Reg64,
        rows: u32,
    ) -> bool {
        &&& self.rows == rows
        &&& symbol(bank, reg) == Some((self.region, self.relative))
        &&& forall|p: placement::Placement| #[trigger]
            placement::admissible(l, p) ==> {
                let r = placement::binding(l, p, self.region);
                &&& r is Some && r->Some_0.bytes == self.bytes
            }
    }

    pub(in crate::scalar) fn key(&self, line: u32, k: u32) -> (out: Option<(u32, u32)>)
        ensures
            out is Some ==> out->Some_0.1 % 16 == 0,
            out is Some ==> forall|l: &CoreLaunch, bank: &AddrBank, reg: Reg64, rows: u32|
             #[trigger]
                self.matches_operand(l, bank, reg, rows) ==> forall|
                    s: &OpSpec,
                    p: placement::Placement,
                    ctx: ThreadContext,
                    t: ThreadState,
                | #[trigger]
                    super::placed(s, l, p, bank, ctx, t) && placement::admissible(l, p) ==> {
                        let r = placement::binding(l, p, out->Some_0.0);
                        let word = spec_current_rd(t, reg);
                        &&& word is Ok && r is Some
                        &&& out->Some_0.1 + 16 <= r->Some_0.bytes
                        &&& placed::resolve(l, p, word->Ok_0, rows as int, line as int, k as int)
                            == Some(r->Some_0.base + out->Some_0.1)
                    },
    {
        let off = relative_row(self.relative, self.bytes, self.rows, line, k)?;
        Some((self.region, off))
    }
}

pub(in crate::scalar) fn bind(l: &CoreLaunch, bank: &AddrBank, reg: Reg64, rows: u32) -> (out:
    Option<Bound>)
    ensures
        out is Some ==> out->Some_0.matches_operand(l, bank, reg, rows),
{
    let (region, relative) = current(bank, reg)?;
    let decl = verikernel_format::emit::find_shared_decl(l, region)?;
    proof {
        let i = choose|i: int|
            0 <= i < l.shared_regions@.len() && #[trigger] l.shared_regions@[i] == *decl;
        assert forall|p: placement::Placement| #[trigger] placement::admissible(l, p) implies {
            let r = placement::binding(l, p, region);
            &&& r is Some && r->Some_0.bytes == decl.count
        } by {
            crate::model_proofs::launch_placement::placement::lemma_binding(l, p, i);
        }
    }
    Some(Bound { region, relative, bytes: decl.count, rows })
}

/// A symbolic global pointer cannot supply descriptor bits. For every state
/// represented by this bank, a successful result uses the current R64 value.
pub fn register_row(
    bank: &AddrBank,
    reg: Reg64,
    base: u32,
    bytes: u32,
    rows: u32,
    line: u32,
    k: u32,
) -> (out: Option<u32>)
    ensures
        out is Some ==> forall|s: &OpSpec, ctx: ThreadContext, pre: ThreadState| #[trigger]
            represented(s, bank, ctx, pre) ==> {
                let word = spec_current_rd(pre, reg);
                let range = SharedRange { base, bytes: bytes as nat };
                &&& word is Ok
                &&& model::row(word->Ok_0, range, rows as int, line as int, k as int) == Some(
                    out->Some_0 as int,
                )
            },
{
    let Word::Integer(word) = read_rd(bank, reg)? else { return None };
    row(word, base, bytes, rows, line, k)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cores_from_the_current_register() {
        // Window [512, 2624), matrix [576, 2624). Two columns per core.
        let mut bank = empty(0, 2, 0);
        let reg = Reg64 { id: 1 };
        let lookup = |b: &AddrBank, i, k| register_row(b, reg, 512, 2112, 64, i, k);
        assert_eq!(lookup(&bank, 0, 0), None);
        bank.rd[1] = Some(Wide::Plain(Word::Integer(0x0010_0008_0024)));
        assert_eq!(lookup(&bank, 0, 0), Some(576));
        assert_eq!(lookup(&bank, 0, 7), Some(576));
        assert_eq!(lookup(&bank, 0, 8), Some(704));
        assert_eq!(lookup(&bank, 7, 15), Some(816));
        assert_eq!(lookup(&bank, 8, 0), Some(832));
        assert_eq!(lookup(&bank, 63, 15), Some(2608));
        assert_eq!(lookup(&bank, 64, 0), None);
        bank.rd[1] = Some(Wide::Plain(Word::Pointer {
            buffer: 0,
            offset: 0,
        }));
        assert_eq!(lookup(&bank, 0, 0), None);
    }

    #[test]
    fn b_planes_and_padded_offsets() {
        // N=24, window [4096, 4928), two consecutive 384-byte K planes.
        let word = 0x0008_0018_0104;
        assert_eq!(
            decode(word),
            Some(Descriptor {
                start: 4160,
                leading: 384,
                stride: 128
            })
        );
        assert_eq!(row(word, 4096, 832, 24, 8, 0), Some(4288));
        assert_eq!(row(word, 4096, 832, 24, 8, 8), Some(4672));
        assert_eq!(row(word, 4096, 832, 24, 23, 15), Some(4912));
        assert_eq!(row(word, 4096, 831, 24, 23, 15), None);
        // Neither a later row inside an adjacent window nor a row that
        // crosses into it can justify changing the descriptor's region.
        assert_eq!(row(word, 4544, 384, 24, 0, 8), None);
        assert_eq!(row(word, 4096, 456, 24, 0, 8), None);
        assert_eq!(row(0x0016_000c_0104, 4096, 2048, 24, 17, 9), Some(5072));
    }

    #[test]
    fn window_and_rows_never_wrap() {
        let last = 0x0010_0008_3fff;
        assert_eq!(row(last, 262128, 16, 8, 0, 0), Some(262128));
        assert_eq!(row(last, 262128, 17, 8, 0, 0), None);
        assert_eq!(row(last, 262128, 16, 8, 1, 0), None);
        assert_eq!(row(last, 262127, 17, 8, 0, 0), None);
        let zero = 0x0010_0008_0000;
        assert_eq!(row(zero, 0, 8192, 256, 255, 15), Some(8176));
        assert_eq!(row(zero, 262144, 8192, 256, 255, 15), None);
        assert_eq!(row(zero, 0, u32::MAX, 8, 0, 0), None);
        assert_eq!(row(last, u32::MAX - 15, 32, 8, 0, 0), None);
        assert_eq!(
            decode(0x3fff_3fff_3fff),
            Some(Descriptor {
                start: 262128,
                leading: 262128,
                stride: 262128
            })
        );
        assert_eq!(row(0x3fff_3fff_3fff, 0, 262144, 256, 255, 15), None);
    }

    #[test]
    fn relative_rows_never_spill_into_a_neighbor() {
        // Base plus 16 bytes of padding, 64x16 BF16 in core order.
        let word = 0x0010_0008_0001;
        assert_eq!(relative_row(word, 2064, 64, 0, 0), Some(16));
        assert_eq!(relative_row(word, 2064, 64, 63, 15), Some(2048));
        assert_eq!(relative_row(word, 2063, 64, 63, 15), None);
        assert_eq!(relative_row(word, 2064, 64, 64, 0), None);
        // A later row cannot borrow low bits from a nearby declaration.
        assert_eq!(relative_row(0x0010_0008_3fff, 2064, 64, 1, 0), None);
        assert_eq!(relative_row(0x0010_0008_4000, 2064, 64, 0, 0), None);
    }

    #[test]
    fn unsupported_fields_and_dimensions() {
        let word = 0x0010_0008_0000;
        for bit in (14..16).chain(30..32).chain(46..64) {
            assert_eq!(decode(word | (1 << bit)), None);
        }
        assert_eq!(decode(0x0010_0000_0000), None);
        assert_eq!(decode(0x0000_0008_0000), None);
        for n in [0, 1, 7, 9, 255, 264, u32::MAX] {
            assert_eq!(row(word, 0, 8192, n, 0, 0), None);
        }
        assert_eq!(row(word, 0, 0, 8, 0, 0), None);
        assert_eq!(row(word, 0, 8192, 8, 0, 16), None);
        assert_eq!(row(word, 0, 8192, 8, u32::MAX, u32::MAX), None);
    }
}
