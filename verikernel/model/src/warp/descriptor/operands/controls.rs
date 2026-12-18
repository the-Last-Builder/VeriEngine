//! N=24, reversed D ids, two dense tiles in a declaration above the first
//! descriptor period. These are input images, not reachability premises.
use super::*;
use crate::launch::SharedElemKind;
use crate::satisfaction;
use std::sync::Arc;

verus! {

// Specify only the contents of caller-owned vectors and launch fields.
spec fn example(l: &CoreLaunch, d: Arc<Vec<RegF32>>) -> bool {
    let ds = l.shared_regions@;
    &&& l.entry_name@ == seq![b'k'] && l.params@.len() == 0
    &&& l.target_arch == TargetArch::Sm90a
    &&& l.static_smem_bytes == 2816 && l.max_smem_limit == 2816 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 7 && ds[0].name@ == seq![b'x'] && ds[0].count == 2816
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1 && ds[0].elem_kind
        == SharedElemKind::B8
    &&& d@ == Seq::new(12, |i: int| RegF32 { id: (11 - i) as u32 })
}

spec fn placement() -> Placement {
    Placement { origin: 262144, offsets: seq![0nat] }
}

spec fn inst(d: Arc<Vec<RegF32>>, ss: bool, scale: bool) -> KernelInst {
    let b = Reg64 { id: 1 };
    if ss {
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: d,
            desc_a: Reg64 { id: 0 },
            desc_b: b,
            n_dim: 24,
            scale_d: scale,
            trans_a: false,
            trans_b: false,
        }
    } else {
        let r = Reg32 { id: 2 };
        KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs: d,
            a_r4: [r, r, r, Reg32 { id: 0 }],
            desc_b: b,
            n_dim: 24,
            scale_d: scale,
            trans_b: false,
        }
    }
}

spec fn snapshot(ss: bool, init: bool) -> Snapshot {
    let lo = if ss {
        262144int
    } else {
        264192int
    };
    let keys = set_int_range(lo, 264960).filter(|h: int| h % 2 == 0);
    Snapshot {
        threads: Seq::new(
            128,
            |t: int|
                ThreadState {
                    rd: seq![
                        if ss {
                            Some(0x001000080000int)
                        } else {
                            None
                        },
                        Some(0x001000080080int),
                    ],
                    r: if ss {
                        seq![]
                    } else {
                        seq![
                            Some(
                                if t == 101 {
                                    0xc0004000int
                                } else {
                                    0int
                                },
                            ),
                            None,
                            Some(0x3f803f80int),
                        ]
                    },
                    f: Seq::new(
                        12,
                        |i: int|
                            if init {
                                Some(0x3f800000int + 16 * t + i)
                            } else {
                                None
                            },
                    ),
                    ..spec_initial_state_for_counts(0, 0, 0, 0, 0, Map::empty())
                },
        ),
        shared: Map::new(
            keys,
            |h: int|
                if h < 264192 {
                    0x4000u16
                } else {
                    0x3f80u16
                },
        ),
    }
}

spec fn offset(line: int, k: int) -> int {
    256 * (line / 8) + 16 * (line % 8) + 128 * (k / 8)
}

// Keep declaration-pair uniqueness out of the double-quantified tile proof.
proof fn sample_binding(l: &CoreLaunch, d: Arc<Vec<RegF32>>) -> (range: SharedRange)
    requires
        example(l, d),
    ensures
        admissible(l, placement()),
        binding(l, placement(), 7) == Some(range),
        range.base == 262144 && range.bytes == 2816,
{
    reveal_with_fuel(declared_bytes, 2);
    let p = placement();
    assert(sizes(l) =~= seq![2816nat]);
    assert(satisfaction::kernel_symbol(l.shared_regions@[0].name@));
    assert(l.shared_regions@[0].name@ != l.entry_name@) by {
        assert(l.shared_regions@[0].name@[0] != l.entry_name@[0]);
    }
    assert(static_shared(l));
    assert(admissible(l, p));
    lemma_binding(l, p, 0)
}

proof fn sample_tile(l: &CoreLaunch, d: Arc<Vec<RegF32>>, ss: bool, init: bool, id: u32, n: int)
    requires
        example(l, d),
        (id == 0 && n == 64 && ss) || (id == 1 && n == 24),
    ensures
        admissible(l, placement()),
        ({
            let x = snapshot(ss, init);
            let r = Reg64 { id };
            let start = if id == 0 {
                262144int
            } else {
                264192int
            };
            &&& tile(l, placement(), x, r, n)
            &&& forall|line: int, k: int|
                coordinate(n, line, k) ==> {
                    let h = #[trigger] half(l, placement(), x, r, n, line, k);
                    &&& h == start + offset(line, k) + 2 * (k % 8)
                    &&& start <= h < start + 32 * n && h % 2 == 0
                }
        }),
{
    hide(admissible);
    hide(binding);
    hide(resolve);
    let p = placement();
    let range = sample_binding(l, d);
    let x = snapshot(ss, init);
    let r = Reg64 { id };
    let desc = Descriptor {
        start: if id == 0 {
            0
        } else {
            2048
        },
        leading: 128,
        stride: 256,
    };
    assert(word(x, r) == encode(desc));
    assert forall|line: int, k: int| coordinate(n, line, k) implies #[trigger] resolve(
        l,
        p,
        word(x, r),
        n,
        line,
        k,
    ) == Some(262144 + desc.start + offset(line, k)) by {
        let relative = SharedRange { base: 0, bytes: range.bytes };
        lemma_dense(desc, relative, n, line, k, line, k);
        assert((line / 8) * desc.stride + (k / 8) * desc.leading == 256 * (line / 8) + 128 * (k
            / 8)) by (nonlinear_arith)
            requires
                desc.stride == 256,
                desc.leading == 128,
        ;
        assert(row_address(desc, line, k) == desc.start + offset(line, k));
        lemma_resolve(l, p, 7, range, encode(desc), n, line, k, desc.start + offset(line, k));
    }
}

proof fn sample_ready(l: &CoreLaunch, d: Arc<Vec<RegF32>>, ss: bool, init: bool, scale: bool)
    requires
        example(l, d),
        scale ==> init,
    ensures
        ready(l, placement(), snapshot(ss, init), inst(d, ss, scale)),
{
    let p = placement();
    let x = snapshot(ss, init);
    let op = inst(d, ss, scale);
    let lo = if ss {
        262144int
    } else {
        264192int
    };
    lemma_int_range(lo, 264960);
    sample_tile(l, d, ss, init, 1, 24);
    if ss {
        sample_tile(l, d, ss, init, 0, 64);
    }
    assert(addressable(l, p, x, op));
    assert forall|h: int| #[trigger]
        footprint(l, p, x, op).contains(h) implies x.shared.dom().contains(h) by {
        let (row, col, k) = lemma_footprint(l, p, x, op, h);
        assert(264192 <= b_key(l, p, x, op, col, k) < 264960);
        if ss {
            assert(262144 <= a_key(l, p, x, op, row, k) < 264192);
        }
    }
    assert(matrix::valid_shared(x.shared));
    assert(d@.no_duplicates());
    assert forall|t: int| 0 <= t < 128 implies spec_state_well_formed(#[trigger] x.threads[t]) by {}
    if !ss {
        let a = op->WgmmaMmaAsyncRsBf16_a_r4;
        assert forall|t: int, j: int| 0 <= t < 128 && 0 <= j < 4 implies #[trigger] spec_current_r(
            x.threads[t],
            a[j],
        ) is Ok by {
            assert(j == 0 || j == 1 || j == 2 || j == 3);
        }
    }
}

proof fn routed(l: &CoreLaunch, d: Arc<Vec<RegF32>>)
    requires
        example(l, d),
{
    // Consume the proved tile bounds and term projections without opening
    // placement search or register-bank invariants at each physical slot.
    hide(admissible);
    hide(tile);
    hide(half);
    hide(dot);
    hide(footprint);
    hide(spec_state_well_formed);
    let p = placement();
    let ss = inst(d, true, false);
    let rs = inst(d, false, true);
    let x = snapshot(true, false);
    let y = snapshot(false, true);
    sample_ready(l, d, true, false, false);
    sample_ready(l, d, false, true, true);
    sample_tile(l, d, true, false, 0, 64);
    sample_tile(l, d, true, false, 1, 24);
    sample_tile(l, d, false, true, 1, 24);
    lemma_term(l, p, x, ss, 57, 21, 11);
    lemma_term(l, p, y, rs, 57, 21, 10);
    lemma_term(l, p, y, rs, 57, 21, 11);
    assert(d_slot(57, 21) == (102, 11) && a_slot(57, 11) == (101, 3, 1));
    assert(a_key(l, p, x, ss, 57, 11) == 262144 + 1942);
    assert(b_key(l, p, x, ss, 21, 11) == 262144 + 2774);
    let s = dot(l, p, x, ss, 57, 21);
    let r = dot(l, p, y, rs, 57, 21);
    assert(s.a[11] == 0x4000 && s.b[11] == 0x3f80 && s.c == 0);
    assert(r.a[10] == 0x4000 && r.a[11] == 0xc000 && r.b[11] == 0x3f80);
    assert(r.c == 0x3f800000 + 16 * 102);
    lemma_int_range(264192, 264960);
    assert(!y.shared.dom().contains(262144int + 1942));
    assert(!footprint(l, p, y, rs).contains(262144int + 1942));
}

proof fn scale_control(l: &CoreLaunch, d: Arc<Vec<RegF32>>, ss: bool)
    requires
        example(l, d),
{
    let p = placement();
    let x = snapshot(ss, false);
    let y = snapshot(ss, true);
    sample_ready(l, d, ss, false, false);
    sample_ready(l, d, ss, true, false);
    let op = inst(d, ss, false);
    lemma_term(l, p, x, op, 57, 21, 11);
    lemma_term(l, p, y, op, 57, 21, 11);
    assert(dot(l, p, x, op, 57, 21).c == 0 && dot(l, p, y, op, 57, 21).c == 0);
    let add = inst(d, ss, true);
    assert(spec_current_f(x.threads[102], destinations(add)[11]) is Err);
    assert(!ready(l, p, x, add));
}

proof fn missing_half(l: &CoreLaunch, d: Arc<Vec<RegF32>>, ss: bool)
    requires
        example(l, d),
{
    let p = placement();
    let op = inst(d, ss, false);
    let x = snapshot(ss, false);
    sample_ready(l, d, ss, false, false);
    lemma_addresses(l, p, x, op, 57, 21, 11);
    let h = if ss {
        a_key(l, p, x, op, 57, 11)
    } else {
        b_key(l, p, x, op, 21, 11)
    };
    let missing = Snapshot { shared: x.shared.remove(h), ..x };
    lemma_pre_read(l, p, x, missing, op);
    assert(footprint(l, p, missing, op).contains(h));
    assert(!ready(l, p, missing, op));
}

proof fn changed_descriptor(l: &CoreLaunch, d: Arc<Vec<RegF32>>, ss: bool)
    requires
        example(l, d),
{
    let p = placement();
    let op = inst(d, ss, false);
    let x = snapshot(ss, false);
    sample_ready(l, d, ss, false, false);
    let bad = Snapshot {
        threads: x.threads.update(127, spec_set_rd(x.threads[127], 1, 0x001000080081)),
        ..x
    };
    assert(spec_current_rd(bad.threads[127], desc_b(op)) != Ok(word(bad, desc_b(op))));
    assert(!addressable(l, p, bad, op));
    let swizzle = 0x4000001000080080int;
    let alt = Snapshot {
        threads: Seq::new(128, |t: int| spec_set_rd(x.threads[t], 1, swizzle)),
        ..x
    };
    assert(decode(swizzle) is None);
    assert(resolve(l, p, word(alt, desc_b(op)), width(op), 0, 0) is None);
    assert(!addressable(l, p, alt, op));
}

proof fn register_controls(l: &CoreLaunch, d: Arc<Vec<RegF32>>)
    requires
        example(l, d),
{
    let p = placement();
    let x = snapshot(false, false);
    let op = inst(d, false, false);
    sample_ready(l, d, false, false, false);
    let s = x.threads[101];
    let missing = ThreadState { r: s.r.update(0, None), ..s };
    let y = Snapshot { threads: x.threads.update(101, missing), ..x };
    lemma_pre_read(l, p, x, y, op);
    assert(spec_current_r(y.threads[101], op->WgmmaMmaAsyncRsBf16_a_r4[3]) is Err);
    assert(!ready(l, p, y, op));
    let small = ThreadState { f: s.f.take(11), ..s };
    let z = Snapshot { threads: x.threads.update(101, small), ..x };
    assert(destinations(op)[0].id == z.threads[101].f.len());
    if ready(l, p, z, op) {
        lemma_term(l, p, z, op, 49, 2, 0);
        assert(d_slot(49, 2) == (101, 0));
        assert(false);
    }
}

// In SS all cells see 16 products of 2 * 1 and no old C.
spec fn reference() -> Bf16Dot {
    Bf16Dot { a: Seq::new(16, |_: int| 0x4000u16), b: Seq::new(16, |_: int| 0x3f80u16), c: 0 }
}

proof fn reference_words()
    ensures
        reference().permits(TargetArch::Sm90a, 0x42000000),
        !reference().permits(TargetArch::Sm90a, 0x42040000),
{
    use verimath_model::number::*;
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    assert(reference().permits(TargetArch::Sm90a, 0x42000000)) by (compute_only);
    assert(!reference().permits(TargetArch::Sm90a, 0x42040000)) by (compute_only);
}

proof fn ss_cell(l: &CoreLaunch, d: Arc<Vec<RegF32>>, row: int, col: int)
    requires
        example(l, d),
        0 <= row < 64,
        0 <= col < 24,
    ensures
        dot(l, placement(), snapshot(true, false), inst(d, true, false), row, col) == reference(),
{
    let p = placement();
    let x = snapshot(true, false);
    let op = inst(d, true, false);
    sample_ready(l, d, true, false, false);
    sample_tile(l, d, true, false, 0, 64);
    sample_tile(l, d, true, false, 1, 24);
    let v = dot(l, p, x, op, row, col);
    assert forall|k: int| #![trigger v.a[k]] #![trigger v.b[k]] 0 <= k < 16 implies v.a[k] == 0x4000
        && v.b[k] == 0x3f80 by {
        lemma_term(l, p, x, op, row, col, k);
        assert(a_key(l, p, x, op, row, k) < 264192);
        assert(b_key(l, p, x, op, col, k) >= 264192);
    }
    assert(v.a =~= reference().a);
    assert(v.b =~= reference().b);
}

proof fn joint_write(l: &CoreLaunch, d: Arc<Vec<RegF32>>)
    requires
        example(l, d),
{
    hide(Bf16Dot::permits);
    hide(dot);
    let p = placement();
    let x = snapshot(true, false);
    let op = inst(d, true, false);
    sample_ready(l, d, true, false, false);
    reference_words();
    let w = Seq::new(128, |_: int| Seq::new(12, |i: int| (d@[i], 0x42000000u32)));
    assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < 12 implies {
        let (r, c) = d_coord(t, i);
        let (dst, bits) = #[trigger] w[t][i];
        &&& dst == destinations(op)[i]
        &&& dot(l, p, x, op, r, c).permits(l.target_arch, bits)
    } by {
        lemma_d_coord(24, t, i);
        let (r, c) = d_coord(t, i);
        ss_cell(l, d, r, c);
    }
    assert(writes(l, p, x, op, w));
    lemma_output(l, p, x, op, w, 57, 21);
    assert(w[102][11] == (RegF32 { id: 0 }, 0x42000000u32));
    let bad = w.update(102, w[102].update(11, (d@[11], 0x42040000u32)));
    if writes(l, p, x, op, bad) {
        lemma_output(l, p, x, op, bad, 57, 21);
        ss_cell(l, d, 57, 21);
        assert(false);
    }
}

} // verus!
