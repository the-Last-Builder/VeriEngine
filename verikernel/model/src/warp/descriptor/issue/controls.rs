//! Input images, not a launch or an execution witness. SS reads A and B
//! from one declaration; RS has only its B prefix and reads register zero.
use super::*;
use crate::launch::{
    placement::{self, descriptor},
    TargetArch,
};
use crate::warp::{descriptor::*, matrix::SharedRange};
use std::sync::Arc;
use verimath_model::analysis::Cut;
use vstd::set_lib::*;

verus! {

spec fn example(l: &CoreLaunch, p: Placement, d: Arc<Vec<RegF32>>) -> bool {
    &&& l.target_arch == TargetArch::Sm90a
    &&& placement::binding(l, p, 7) == Some(SharedRange { base: 0, bytes: 2048 })
    &&& d@ == Seq::new(12, |i: int| RegF32 { id: (12 - i) as u32 })
}

spec fn inst(d: Arc<Vec<RegF32>>, rs: bool, scale: bool) -> KernelInst {
    let b = Reg64 { id: 0 };
    if rs {
        let r = Reg32 { id: 0 };
        KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs: d,
            a_r4: [r, r, r, r],
            desc_b: b,
            n_dim: 24,
            scale_d: scale,
            trans_b: false,
        }
    } else {
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: d,
            desc_a: b,
            desc_b: b,
            n_dim: 24,
            scale_d: scale,
            trans_a: false,
            trans_b: false,
        }
    }
}

spec fn image(rs: bool, init: bool) -> Image {
    let keys = set_int_range(
        0,
        if rs {
            768
        } else {
            2048
        },
    ).filter(|h: int| h % 2 == 0);
    let s = ThreadState {
        rd: seq![Some(0x001000080000int)],
        r: if rs {
            seq![Some(0int)]
        } else {
            seq![]
        },
        f: Seq::new(
            13,
            |i: int|
                if i == 0 {
                    Some(0x3f800000int)
                } else if init {
                    Some(0int)
                } else {
                    None
                },
        ),
        ..spec_initial_state_for_counts(0, 0, 0, 0, 0, Map::empty())
    };
    let regs = map![0u32 => Cut::point(9real)];
    let v = IdealValues {
        regs: if init {
            regs.insert(1, Cut::point(3real))
        } else {
            regs
        },
        ..empty_ideal()
    };
    let packed = if rs {
        map![(0u32,0int) => Cut::point(2real), (0u32,1int) => Cut::point(2real)]
    } else {
        Map::empty()
    };
    Image {
        warps: Seq::new(
            4,
            |_: int|
                WarpState {
                    threads: Seq::new(32, |_: int| s),
                    ideals: Seq::new(32, |_: int| v),
                    traces: Seq::new(32, |_: int| Seq::empty()),
                },
        ),
        packed: Seq::new(4, |_: int| Seq::new(32, |_: int| packed)),
        shared: Map::new(keys, |_: int| 0u16),
        values: Map::new(keys, |_: int| Cut::point(1real)),
    }
}

proof fn dense(l: &CoreLaunch, p: Placement, d: Arc<Vec<RegF32>>, rs: bool, init: bool, n: int)
    requires
        example(l, p, d),
        n == 24 || n == 64 && !rs,
    ensures
        ({
            let s = snapshot(image(rs, init));
            let b = Reg64 { id: 0 };
            &&& tile(l, p, s, b, n)
            &&& forall|r: int, k: int|
                coordinate(n, r, k) ==> 0 <= #[trigger] half(l, p, s, b, n, r, k) < 32 * n
        }),
{
    let s = snapshot(image(rs, init));
    let b = Reg64 { id: 0 };
    let a = Descriptor { start: 0, stride: 256, leading: 128 };
    let range = SharedRange { base: 0, bytes: 2048 };
    assert(word(s, b) == encode(a));
    assert forall|r: int, k: int| coordinate(n, r, k) implies {
        let h = #[trigger] descriptor::resolve(l, p, word(s, b), n, r, k);
        &&& h is Some && 0 <= h->Some_0 && h->Some_0 + 16 <= 32 * n
    } by {
        lemma_dense(a, range, n, r, k, r, k);
        lemma_dense(a, SharedRange { base: 0, bytes: (32 * n) as nat }, n, r, k, r, k);
        descriptor::lemma_resolve(l, p, 7, range, encode(a), n, r, k, row_address(a, r, k));
    }
}

proof fn inputs(l: &CoreLaunch, p: Placement, d: Arc<Vec<RegF32>>, rs: bool, init: bool)
    requires
        example(l, p, d),
    ensures
        defined(l, p, image(rs, init), inst(d, rs, init)),
{
    let x = image(rs, init);
    let s = snapshot(x);
    let op = inst(d, rs, init);
    let b = Reg64 { id: 0 };
    placement::lemma_bound_region(l, p, 7, SharedRange { base: 0, bytes: 2048 });
    dense(l, p, d, rs, init, 24);
    if !rs {
        dense(l, p, d, rs, init, 64);
    }
    assert(addressable(l, p, s, op));
    lemma_int_range(
        0,
        if rs {
            768
        } else {
            2048
        },
    );
    assert forall|h: int| #[trigger]
        footprint(l, p, s, op).contains(h) implies s.shared.dom().contains(h) by {
        let (r, c, k) = lemma_footprint(l, p, s, op, h);
        assert(0 <= half(l, p, s, b, 24, c, k) < 768);
        if !rs {
            assert(0 <= half(l, p, s, b, 64, r, k) < 2048);
        }
    }
    assert(d@.no_duplicates());
    assert forall|t: int| 0 <= t < 128 implies spec_state_well_formed(#[trigger] s.threads[t]) by {}
    if rs {
        let a = op->WgmmaMmaAsyncRsBf16_a_r4;
        assert forall|j: int| 0 <= j < 4 implies #[trigger] a[j].id == 0 by {
            assert(j == 0 || j == 1 || j == 2 || j == 3);
        }
    }
    if init {
        assert(Storage::F32.finite(0)) by (compute_only);
        assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < 12 implies #[trigger] ideal_reg(
            s.threads[t],
            x.warps[t / 32].ideals[t % 32],
            d@[i],
        ) is Some by {
            assert(spec_current_f(s.threads[t], d@[i]) == Ok(0int));
        }
    }
}

spec fn zeros() -> Bf16Dot {
    Bf16Dot { a: Seq::new(16, |_: int| 0u16), b: Seq::new(16, |_: int| 0u16), c: 0 }
}

proof fn words()
    ensures
        zeros().permits(TargetArch::Sm90a, 0),
        zeros().permits(TargetArch::Sm90a, 0x80000000),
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
    assert(zeros().permits(TargetArch::Sm90a, 0)) by (compute_only);
    assert(zeros().permits(TargetArch::Sm90a, 0x80000000)) by (compute_only);
}

proof fn cell(
    l: &CoreLaunch,
    p: Placement,
    d: Arc<Vec<RegF32>>,
    rs: bool,
    init: bool,
    r: int,
    c: int,
)
    requires
        example(l, p, d),
        0 <= r < 64,
        0 <= c < 24,
    ensures
        dot(l, p, snapshot(image(rs, init)), inst(d, rs, init), r, c) == zeros(),
        ({
            let x = image(rs, init);
            let op = inst(d, rs, init);
            forall|k: int|
                0 <= k < 16 ==> #[trigger] product(l, p, x, op, r, c, k) == if rs {
                    Cut::point(2real)
                } else {
                    Cut::point(1real)
                }
        }),
{
    hide(ready);
    hide(tile);
    hide(half);
    hide(dot);
    let x = image(rs, init);
    let op = inst(d, rs, init);
    inputs(l, p, d, rs, init);
    super::lemma_term(l, p, x, op, r, c, 0);
    let v = dot(l, p, snapshot(x), op, r, c);
    assert forall|k: int|
        #![trigger v.a[k]]
        #![trigger v.b[k]]
        #![trigger product(l,p,x,op,r,c,k)]
        0 <= k < 16 implies {
        &&& v.a[k] == 0 && v.b[k] == 0
        &&& product(l, p, x, op, r, c, k) == if rs {
            Cut::point(2real)
        } else {
            Cut::point(1real)
        }
    } by {
        super::lemma_term(l, p, x, op, r, c, k);
        verimath_model::analysis::ring::lemma_mul_points(1real, 1real);
        verimath_model::analysis::ring::lemma_mul_points(2real, 1real);
        if rs {
            let (u, i, h) = a_slot(r, k);
            assert(i == 0 || i == 1 || i == 2 || i == 3);
            assert(h == 0 || h == 1);
        }
    }
    assert(v.a =~= zeros().a);
    assert(v.b =~= zeros().b);
    lemma_d_slot(24, r, c);
    let (t, i) = d_slot(r, c);
    assert(1 <= d@[i].id <= 12);
}

proof fn constant(f: spec_fn(int) -> Cut, a: real, seed: real)
    requires
        forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == Cut::point(a),
    ensures
        Cut::point(seed).add(quantity::sum_cuts(16, f)) == Cut::point(seed + 16real * a),
{
    let g = |_: int| exact(a);
    quantity::lemma_sum_points(seed, 16, g, f);
    reveal_with_fuel(sum, 17);
}

proof fn expected(l: &CoreLaunch, p: Placement, d: Arc<Vec<RegF32>>, rs: bool, init: bool)
    requires
        example(l, p, d),
    ensures
        ideal(l, p, image(rs, init), inst(d, rs, init), 57, 21) == Cut::point(
            (if rs {
                32real
            } else {
                16real
            }) + (if init {
                3real
            } else {
                0real
            }),
        ),
{
    hide(ready);
    hide(dot);
    hide(product);
    let x = image(rs, init);
    let op = inst(d, rs, init);
    cell(l, p, d, rs, init, 57, 21);
    constant(
        |k: int| product(l, p, x, op, 57, 21, k),
        if rs {
            2real
        } else {
            1real
        },
        if init {
            3real
        } else {
            0real
        },
    );
    assert(d_slot(57, 21) == (102, 11));
    if init {
        assert(Storage::F32.finite(0)) by (compute_only);
        assert(ideal_reg(snapshot(x).threads[102], x.warps[3].ideals[6], d@[11]) == Some(
            Cut::point(3real),
        ));
    } else {
        assert(x.warps[3].threads[6].f[1] is None && x.warps[3].ideals[6].regs.get(1) is None);
    }
}

// Change only the requested sign at (57,21): thread 102 slot 11 is
// warp 3 lane 6, *physical* id 1. F0 and its unrelated override survive.
proof fn fidelity(
    l: &CoreLaunch,
    p: Placement,
    d: Arc<Vec<RegF32>>,
    rs: bool,
    init: bool,
    negative: bool,
)
    requires
        example(l, p, d),
{
    hide(Bf16Dot::permits);
    hide(ready);
    hide(dot);
    hide(post);
    hide(response);
    hide(ideal);
    hide(ideal_reg);
    hide(product);
    let x = image(rs, init);
    let op = inst(d, rs, init);
    inputs(l, p, d, rs, init);
    words();
    let bits = if negative {
        0x80000000u32
    } else {
        0u32
    };
    let w = Seq::new(
        128,
        |t: int|
            Seq::new(
                12,
                |i: int|
                    (
                        d@[i],
                        if t == 102 && i == 11 {
                            bits
                        } else {
                            0u32
                        },
                    ),
            ),
    );
    assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < 12 implies {
        let (r, c) = d_coord(t, i);
        &&& dot(l, p, snapshot(x), op, r, c).permits(l.target_arch, (#[trigger] w[t][i]).1)
        &&& w[t][i].0 == destinations(op)[i]
    } by {
        lemma_d_coord(24, t, i);
        let (r, c) = d_coord(t, i);
        cell(l, p, d, rs, init, r, c);
    }
    lemma_exact(l, p, x, op, w);
    lemma_cell(l, p, x, op, w, 57, 21);
    lemma_frame(l, p, x, op, w, 102);
    let y = response(l, p, x, op, w)->Some_0;
    let u = y.warps[3].threads[6];
    let v = y.warps[3].ideals[6];
    assert(d_slot(57, 21) == (102, 11));
    assert(spec_current_f(u, RegF32 { id: 1 }) == Ok(bits as int));
    assert(!ids(op).contains(0));
    assert(u.f[0] == Some(0x3f800000int) && v.regs.get(0) == Some(Cut::point(9real)));
    assert(u.pc == 1 && u.r == x.warps[3].threads[6].r);
    expected(l, p, d, rs, init);
    let z = if rs {
        32real
    } else {
        16real
    };
    assert(v.regs.get(1) == Some(
        Cut::point(
            z + if init {
                3real
            } else {
                0real
            },
        ),
    ));
    let bad = w.take(127);
    assert(!writes(l, p, snapshot(x), op, bad));
    assert(exists|v: Request| writes(l, p, snapshot(x), op, v)) by {
        assert(writes(l, p, snapshot(x), op, w));
    }
    lemma_available(l, p, x, op, bad);
    assert(response(l, p, x, op, bad) is Some);
    let got = lemma_response(l, p, x, op, bad, response(l, p, x, op, bad)->Some_0);
    assert(got.len() == 128);
}

proof fn missing(l: &CoreLaunch, p: Placement, d: Arc<Vec<RegF32>>, rs: bool)
    requires
        example(l, p, d),
{
    hide(dot);
    hide(post);
    let x = image(rs, false);
    let op = inst(d, rs, false);
    inputs(l, p, d, rs, false);
    let add = inst(d, rs, true);
    assert(spec_current_f(snapshot(x).threads[102], destinations(add)[11]) is Err);
    assert(!defined(l, p, x, add));
    assert(response(l, p, x, add, Seq::empty()) is None);
    let short = Image { warps: x.warps.take(3), ..x };
    assert(!defined(l, p, short, op));
    if rs {
        // A's high half at k=11 is in warp 3 lane 5, not output lane 6.
        let m = x.packed[3][5].remove((0u32, 1int));
        let y = Image { packed: x.packed.update(3, x.packed[3].update(5, m)), ..x };
        assert(snapshot(y) == snapshot(x));
        if defined(l, p, y, op) {
            super::lemma_term(l, p, y, op, 57, 21, 11);
            assert(a_slot(57, 11) == (101, 3, 1));
            assert(false);
        }
        assert(response(l, p, y, op, Seq::empty()) is None);
    } else {
        // SS used no R registers. Adding every packed ideal does not
        // supply the missing physical words if the opcode changes to RS.
        let registers = inst(d, true, false);
        let a = Image { packed: image(true, false).packed, ..x };
        assert(addressable(l, p, snapshot(a), registers));
        assert(spec_current_r(
            snapshot(a).threads[101],
            registers->WgmmaMmaAsyncRsBf16_a_r4[3],
        ) is Err);
        assert(!ready(l, p, snapshot(a), registers));
        assert(!defined(l, p, a, registers));
        let h = a_key(l, p, snapshot(x), op, 57, 11);
        lemma_addresses(l, p, snapshot(x), op, 57, 21, 11);
        let y = Image { values: x.values.remove(h), ..x };
        assert(snapshot(y) == snapshot(x));
        assert(!defined(l, p, y, op));
        let z = Image { shared: x.shared.remove(h), ..x };
        lemma_pre_read(l, p, snapshot(x), snapshot(z), op);
        assert(footprint(l, p, snapshot(z), op).contains(h) && !defined(l, p, z, op));
    }
}

} // verus!
