//! Verified proof lemmas for `warp_descriptor` declarative specifications.
pub mod descriptor {
    use verikernel_model::warp::descriptor::*;
    use verikernel_model::warp::matrix::SharedRange;
    use vstd::arithmetic::div_mod::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_encode(d: Descriptor)
    requires
        legal(d),
    ensures
        0 <= encode(d) < 18446744073709551616,
        decode(encode(d)) == Some(d),
{
    let word = encode(d);
    let a = d.start as int / 16;
    let l = d.leading as int / 16;
    let s = d.stride as int / 16;
    // Supply the quotient and remainder explicitly at each field boundary.
    lemma_fundamental_div_mod_converse(word, 16384, 4 * l + 262144 * s, a);
    lemma_fundamental_div_mod_converse(word, 65536, l + 65536 * s, a);
    lemma_fundamental_div_mod_converse(l + 65536 * s, 16384, 4 * s, l);
    lemma_fundamental_div_mod_converse(word, 4294967296, s, a + 65536 * l);
    lemma_fundamental_div_mod_converse(s, 16384, 0, s);
}

pub proof fn lemma_decode(word: int, d: Descriptor)
    requires
        decode(word) == Some(d),
    ensures
        legal(d),
        0 <= word < 18446744073709551616,
        encode(d) == word,
        forall|other: Descriptor| legal(other) && #[trigger] encode(other) == word ==> other == d,
{
    lemma_encode(d);
    assert forall|other: Descriptor| legal(other) && #[trigger] encode(other) == word implies other
        == d by {
        lemma_encode(other);
    }
}

pub proof fn lemma_row(word: int, range: SharedRange, rows: int, line: int, k: int, a: int)
    requires
        row(word, range, rows, line, k) == Some(a),
    ensures
        coordinate(rows, line, k),
        representable(range),
        decode(word) is Some,
        ({
            let d = decode(word)->Some_0;
            &&& legal(d) && encode(d) == word
            &&& range.base <= d.start <= a && a == row_address(d, line, k)
        }),
        a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes <= 262144,
        ({
            let h = a + 2 * (k % 8);
            &&& h % 2 == 0 && a <= h && h + 2 <= a + 16
            &&& range.base <= h && h + 2 <= range.base + range.bytes
        }),
{
    let d = decode(word)->Some_0;
    let s = line / 8;
    let l = k / 8;
    assert(s * d.stride >= 0 && l * d.leading >= 0) by (nonlinear_arith)
        requires
            s >= 0,
            l >= 0,
    ;
    assert(s * d.stride == 16 * (s * (d.stride / 16))) by (nonlinear_arith)
        requires
            d.stride == 16 * (d.stride / 16),
    ;
    assert(l * d.leading == 16 * (l * (d.leading / 16))) by (nonlinear_arith)
        requires
            d.leading == 16 * (d.leading / 16),
    ;
}

} // verus!
}

pub mod issue {
    use crate::model_proofs::hardware_tensor::feasibility::*;
    use crate::model_proofs::warp_descriptor::operands::*;
    use verikernel_model::fragments;
    use verikernel_model::fragments::warpgroup::*;
    use verikernel_model::hardware::tensor::feasibility::*;
    use verikernel_model::hardware::tensor::Bf16Dot;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement::descriptor::*;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::placement::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
    use verikernel_model::warp::descriptor::issue::*;
    use verikernel_model::warp::descriptor::operands;
    use verikernel_model::warp::descriptor::operands::*;
    use verikernel_model::warp::descriptor::*;
    use verikernel_model::warp::matrix;
    use verikernel_model::warp::matrix::SharedRange;
    use verikernel_model::warp::product as mma;
    use verikernel_model::warp::rounds::words::Packed;
    use verikernel_model::warp::rounds::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::*;
    use vstd::arithmetic::div_mod::*;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

/// The factors of the exact sum and of the physical dot are selected by
/// the same old addresses/slots. No equality of their values is assumed.
pub proof fn lemma_term(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
)
    requires
        defined(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
        0 <= k < 16,
    ensures
        ({
            let s = snapshot(x);
            let v = dot(l, p, s, op, row, col);
            let b = b_key(l, p, s, op, col, k);
            let z = product(l, p, x, op, row, col, k);
            let (t, i) = d_slot(row, col);
            let d = destinations(op)[i];
            &&& v.a.len() == 16 && v.b.len() == 16
            &&& x.shared.contains_key(b) && x.values.contains_key(b) && v.b[k] == x.shared[b]
            &&& match op {
                KernelInst::WgmmaMmaAsyncSsBf16 { .. } => {
                    let a = a_key(l, p, s, op, row, k);
                    &&& x.shared.contains_key(a) && x.values.contains_key(a) && v.a[k]
                        == x.shared[a]
                    &&& z == x.values[a].mul(x.values[b])
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (u, j, h) = a_slot(row, k);
                    let r = spec_current_r(x.warps[u / 32].threads[u % 32], a_r4[j]);
                    let m = x.packed[u / 32][u % 32];
                    &&& 0 <= u < 128 && 0 <= j < 4 && h == k % 2
                    &&& r is Ok && v.a[k] == fragments::bf16_half(r->Ok_0 as u32, h)
                    &&& m.contains_key((a_r4[j].id, h)) && z == m[(a_r4[j].id, h)].mul(x.values[b])
                },
                _ => false,
            }
            &&& if accumulates(op) {
                &&& spec_current_f(x.warps[t / 32].threads[t % 32], d) == Ok(v.c as int)
                &&& ideal_reg(s.threads[t], x.warps[t / 32].ideals[t % 32], d) is Some
            } else {
                v.c == 0
            }
        }),
{
    hide(dot);
    hide(ready);
    hide(ideal_reg);
    crate::model_proofs::warp_descriptor::operands::lemma_term(l, p, snapshot(x), op, row, col, k);
    if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        let (u, j, h) = a_slot(row, k);
        assert(mma::packed_pair(x.packed[u / 32][u % 32], a_r4[j].id));
    }
}

pub proof fn lemma_resolve(l: &CoreLaunch, p: Placement, s: Snapshot, op: KernelInst, w: Request)
    ensures
        writes(l, p, s, op, w) ==> verikernel_model::warp::descriptor::issue::resolve(
            l,
            p,
            s,
            op,
            w,
        ) == Some(w),
        match verikernel_model::warp::descriptor::issue::resolve(l, p, s, op, w) {
            Some(v) => writes(l, p, s, op, v),
            None => forall|v: Request| !#[trigger] writes(l, p, s, op, v),
        },
{
    hide(writes);
}

pub proof fn lemma_response(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    w: Request,
    y: Image,
) -> (v: Request)
    requires
        response(l, p, x, op, w) == Some(y),
    ensures
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, v),
        y == post(l, p, x, op, v),
        writes(l, p, snapshot(x), op, w) ==> v == w,
{
    hide(writes);
    hide(defined);
    hide(post);
    hide(verikernel_model::warp::descriptor::issue::resolve);
    lemma_resolve(l, p, snapshot(x), op, w);
    verikernel_model::warp::descriptor::issue::resolve(l, p, snapshot(x), op, w)->Some_0
}

pub proof fn lemma_available(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request)
    ensures
        response(l, p, x, op, w) is Some <==> defined(l, p, x, op) && exists|v: Request|
            writes(l, p, snapshot(x), op, v),
{
    hide(writes);
    hide(defined);
    hide(post);
    hide(verikernel_model::warp::descriptor::issue::resolve);
    lemma_resolve(l, p, snapshot(x), op, w);
}

pub proof fn lemma_progress(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request)
    requires
        defined(l, p, x, op),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < width(op) ==> fragments::mma_cell_feasible(
                l.target_arch,
                #[trigger] dot(l, p, snapshot(x), op, row, col),
            ),
    ensures
        response(l, p, x, op, w) is Some,
{
    hide(writes);
    hide(ready);
    hide(post);
    hide(verikernel_model::warp::descriptor::issue::resolve);
    hide(dot);
    let s = snapshot(x);
    lemma_cells_compose(l, p, s, op);
    lemma_available(l, p, x, op, w);
}

pub proof fn lemma_cell(
    l: &CoreLaunch,
    p: Placement,
    x: Image,
    op: KernelInst,
    w: Request,
    row: int,
    col: int,
)
    requires
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
        0 <= row < 64,
        0 <= col < width(op),
    ensures
        ({
            let y = post(l, p, x, op, w);
            let (t, i) = d_slot(row, col);
            let d = destinations(op)[i];
            let bits = w[t][i].1;
            let s = y.warps[t / 32].threads[t % 32];
            let v = y.warps[t / 32].ideals[t % 32];
            let z = ideal(l, p, x, op, row, col);
            let a = dot(l, p, snapshot(x), op, row, col);
            &&& 0 <= t < 128 && 0 <= i < width(op) / 2 && d_coord(t, i) == (row, col)
            &&& w[t][i].0 == d && spec_current_f(s, d) == Ok(bits as int)
            &&& v.regs.get(d.id) == Some(z) && ideal_reg(s, v, d) == Some(z)
            &&& a.permits(l.target_arch, bits) && Storage::F32.finite(bits as int)
            &&& a.decoded(16).valid && abs(Storage::F32.decode(bits as int) - a.decoded(16).x)
                <= rat_real(a.radius(l.target_arch))
        }),
{
    hide(Bf16Dot::permits);
    hide(dot);
    hide(ideal);
    hide(ready);
    let s = snapshot(x);
    lemma_output(l, p, s, op, w, row, col);
    let (t, i) = d_slot(row, col);
    let d = destinations(op)[i];
    let bits = w[t][i].1;
    lemma_dot_error(dot(l, p, s, op, row, col), l.target_arch, bits);
    assert(ids(op)[i] == d.id);
    assert(ids(op).contains(d.id));
    let j = slot(op, d.id);
    assert(ids(op)[j] == d.id);
    assert(w[t][j].0 == destinations(op)[j]);
    assert(j == i);
    assert(ids(op).to_set().contains(d.id));
    assert(32 * (t / 32) + t % 32 == t);
    assert(s.threads[t] == x.warps[t / 32].threads[t % 32]);
    let y = post(l, p, x, op, w);
    assert(y.warps[t / 32].threads[t % 32].f[d.id as int] == Some(bits as int));
    assert(y.warps[t / 32].ideals[t % 32].regs.get(d.id) == Some(ideal(l, p, x, op, row, col)));
}

pub proof fn lemma_frame(l: &CoreLaunch, p: Placement, x: Image, op: KernelInst, w: Request, t: int)
    requires
        defined(l, p, x, op),
        writes(l, p, snapshot(x), op, w),
        0 <= t < 128,
    ensures
        ({
            let y = post(l, p, x, op, w);
            let (g, a) = (t / 32, t % 32);
            let u = x.warps[g].threads[a];
            let v = y.warps[g].threads[a];
            let old = x.warps[g].ideals[a];
            let new = y.warps[g].ideals[a];
            &&& shape(y) && y.packed == x.packed && y.shared == x.shared && y.values == x.values
            &&& snapshot(x).threads[t] == u && snapshot(y).threads[t] == v
            &&& y.warps[g].traces == x.warps[g].traces && new.words == old.words
            &&& spec_state_well_formed(v) && spec_same_register_shape(u, v)
            &&& v.pc == u.pc + 1 && v.scalar_ordinal == u.scalar_ordinal
            &&& v.h == u.h && v.r == u.r && v.rd == u.rd && v.p == u.p && v.mem == u.mem
            &&& forall|id: int|
                0 <= id < u.f.len() && (id > u32::MAX || !ids(op).contains(id as u32))
                    ==> #[trigger] v.f[id] == u.f[id]
            &&& forall|id: u32|
                !ids(op).contains(id) ==> #[trigger] new.regs.get(id) == old.regs.get(id)
        }),
{
    hide(writes);
    hide(ideal);
    hide(dot);
    let y = post(l, p, x, op, w);
    let (g, a) = (t / 32, t % 32);
    let u = x.warps[g].threads[a];
    let v = y.warps[g].threads[a];
    let old = x.warps[g].ideals[a];
    let new = y.warps[g].ideals[a];
    assert forall|j: int| 0 <= j < 4 implies full(#[trigger] y.warps[j]) && y.packed[j].len()
        == 32 by {
        assert(full(x.warps[j]));
    }
    assert(spec_state_well_formed(snapshot(x).threads[t]));
    assert(u == snapshot(x).threads[t]);
    assert forall|id: int| 0 <= id < v.f.len() implies match #[trigger] v.f[id] {
        Some(word) => 0 <= word < 4294967296,
        None => true,
    } by {
        if id > u32::MAX || !ids(op).contains(id as u32) {
            assert(v.f[id] == u.f[id]);
        }
    }
    assert forall|id: u32| !ids(op).contains(id) implies #[trigger] new.regs.get(id)
        == old.regs.get(id) by {
        assert(!ids(op).to_set().contains(id));
    }
}

} // verus!
}

pub mod operands {
    use crate::model_proofs::fragments::warpgroup::*;
    use crate::model_proofs::launch_placement::placement::*;
    use crate::model_proofs::warp_descriptor::descriptor::*;
    use verikernel_model::fragments;
    use verikernel_model::fragments::warpgroup::*;
    use verikernel_model::hardware::tensor::feasibility::*;
    use verikernel_model::hardware::tensor::Bf16Dot;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement::descriptor::*;
    use verikernel_model::launch::placement::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
    use verikernel_model::warp::descriptor::operands::*;
    use verikernel_model::warp::descriptor::*;
    use verikernel_model::warp::matrix;
    use verikernel_model::warp::matrix::SharedRange;
    use vstd::arithmetic::div_mod::*;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

/// Resolve in the full address space, even when the declaration crosses
/// a descriptor period. The selected half lies inside the resolved row.
pub proof fn lemma_half(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    reg: Reg64,
    rows: int,
    line: int,
    k: int,
    t: int,
)
    requires
        x.threads.len() == 128,
        tile(l, p, x, reg, rows),
        coordinate(rows, line, k),
        0 <= t < 128,
    ensures
        ({
            let w = word(x, reg);
            let h = half(l, p, x, reg, rows, line, k);
            &&& spec_current_rd(x.threads[t], reg) == Ok(w)
            &&& decode(w) is Some && legal(decode(w)->Some_0)
            &&& resolve(l, p, w, rows, line, k) == Some(h - 2 * (k % 8))
            &&& 0 <= h && h % 2 == 0 && h + 2 <= 4294967296
        }),
{
    let w = word(x, reg);
    assert(resolve(l, p, w, rows, line, k) is Some);
    let d = decode(w)->Some_0;
    lemma_decode(w, d);
    let s = choose|s: Start| matches_start(l, p, d, s);
    lemma_bound_region(l, p, s.id, s.range);
    let a = s.byte + (row_address(d, line, k) - d.start);
    assert(resolve(l, p, w, rows, line, k) == Some(a));
    assert((line / 8) * d.stride == 16 * ((line / 8) * (d.stride / 16))) by (nonlinear_arith)
        requires
            d.stride == 16 * (d.stride / 16),
    ;
    assert((k / 8) * d.leading == 16 * ((k / 8) * (d.leading / 16))) by (nonlinear_arith)
        requires
            d.leading == 16 * (d.leading / 16),
    ;
}

pub proof fn lemma_addresses(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
)
    requires
        addressable(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
        0 <= k < 16,
    ensures
        footprint(l, p, x, op).contains(b_key(l, p, x, op, col, k)),
        op is WgmmaMmaAsyncSsBf16 ==> footprint(l, p, x, op).contains(a_key(l, p, x, op, row, k)),
{
    lemma_int_range(0, 4294967296);
    lemma_half(l, p, x, desc_b(op), width(op), col, k, 0);
    assert(requests(l, p, x, op, row, col, k, b_key(l, p, x, op, col, k)));
    if op is WgmmaMmaAsyncSsBf16 {
        lemma_half(l, p, x, op->WgmmaMmaAsyncSsBf16_desc_a, 64, row, k, 0);
        assert(requests(l, p, x, op, row, col, k, a_key(l, p, x, op, row, k)));
    }
}

/// Conversely there are no extra footprint entries, including for RS.
pub proof fn lemma_footprint(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    h: int,
) -> (cell: (int, int, int))
    requires
        addressable(l, p, x, op),
        footprint(l, p, x, op).contains(h),
    ensures
        requests(l, p, x, op, cell.0, cell.1, cell.2, h),
        0 <= h && h % 2 == 0 && h + 2 <= 4294967296,
{
    let (r, c, k) = choose|r: int, c: int, k: int| requests(l, p, x, op, r, c, k, h);
    if h == b_key(l, p, x, op, c, k) {
        lemma_half(l, p, x, desc_b(op), width(op), c, k, 0);
    } else {
        lemma_half(l, p, x, op->WgmmaMmaAsyncSsBf16_desc_a, 64, r, k, 0);
    }
    (r, c, k)
}

pub proof fn lemma_term(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    row: int,
    col: int,
    k: int,
)
    requires
        ready(l, p, x, op),
        0 <= row < 64,
        0 <= col < width(op),
        0 <= k < 16,
    ensures
        ({
            let v = dot(l, p, x, op, row, col);
            let (t, i) = d_slot(row, col);
            let d = destinations(op)[i];
            let b = b_key(l, p, x, op, col, k);
            &&& v.a.len() == 16 && v.b.len() == 16
            &&& footprint(l, p, x, op).contains(b) && x.shared.contains_key(b) && v.b[k]
                == x.shared[b]
            &&& match op {
                KernelInst::WgmmaMmaAsyncSsBf16 { .. } => {
                    let a = a_key(l, p, x, op, row, k);
                    &&& footprint(l, p, x, op).contains(a) && x.shared.contains_key(a) && v.a[k]
                        == x.shared[a]
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (s, j, h) = a_slot(row, k);
                    let r = spec_current_r(x.threads[s], a_r4[j]);
                    &&& 0 <= s < 128 && 0 <= j < 4 && h == k % 2
                    &&& a_coord(s, j, h) == (row, k)
                    &&& r is Ok && 0 <= r->Ok_0 < 4294967296
                    &&& v.a[k] == fragments::bf16_half(r->Ok_0 as u32, h)
                },
                _ => false,
            }
            &&& 0 <= t < 128 && 0 <= i < destinations(op).len() && d.id < x.threads[t].f.len()
            &&& if accumulates(op) {
                spec_current_f(x.threads[t], d) == Ok(v.c as int)
            } else {
                v.c == 0
            }
        }),
{
    lemma_addresses(l, p, x, op, row, col, k);
    lemma_d_slot(width(op), row, col);
    let (t, i) = d_slot(row, col);
    let c = spec_current_f(x.threads[t], destinations(op)[i]);
    assert(accumulates(op) ==> c is Ok);
    if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = op {
        lemma_a_slot(row, k);
        let (s, j, h) = a_slot(row, k);
        assert(spec_current_r(x.threads[s], a_r4[j]) is Ok);
    }
}

pub proof fn lemma_cells_compose(l: &CoreLaunch, p: Placement, x: Snapshot, op: KernelInst) -> (w:
    Seq<Seq<(RegF32, u32)>>)
    requires
        ready(l, p, x, op),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < width(op) ==> fragments::mma_cell_feasible(
                l.target_arch,
                #[trigger] dot(l, p, x, op, row, col),
            ),
    ensures
        writes(l, p, x, op, w),
{
    hide(Bf16Dot::permits);
    hide(dot);
    let w = Seq::new(
        128,
        |t: int|
            Seq::new(
                destinations(op).len(),
                |i: int|
                    {
                        let (row, col) = d_coord(t, i);
                        let bits = choose|bits: u32|
                            dot(l, p, x, op, row, col).permits(l.target_arch, bits);
                        (destinations(op)[i], bits)
                    },
            ),
    );
    assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < destinations(op).len() implies {
        let (row, col) = d_coord(t, i);
        let (d, bits) = #[trigger] w[t][i];
        &&& d == destinations(op)[i]
        &&& dot(l, p, x, op, row, col).permits(l.target_arch, bits)
    } by {
        lemma_d_coord(width(op), t, i);
        let (row, col) = d_coord(t, i);
        assert(fragments::mma_cell_feasible(l.target_arch, dot(l, p, x, op, row, col)));
    }
    w
}

/// Every legal cell occurs at its physical destination in any allowed result.
pub proof fn lemma_output(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    w: Seq<Seq<(RegF32, u32)>>,
    row: int,
    col: int,
)
    requires
        writes(l, p, x, op, w),
        0 <= row < 64,
        0 <= col < width(op),
    ensures
        ready(l, p, x, op),
        l.target_arch == TargetArch::Sm90a,
        ({
            let (t, i) = d_slot(row, col);
            let (d, bits) = w[t][i];
            &&& 0 <= t < w.len() && 0 <= i < w[t].len() && d_coord(t, i) == (row, col)
            &&& d == destinations(op)[i] && d.id < x.threads[t].f.len()
            &&& 2 * w[t].len() == width(op)
            &&& forall|j: int| 0 <= j < w[t].len() && j != i ==> (#[trigger] w[t][j]).0.id != d.id
            &&& dot(l, p, x, op, row, col).permits(l.target_arch, bits)
        }),
{
    hide(Bf16Dot::permits);
    hide(dot);
    lemma_d_slot(width(op), row, col);
    let (t, i) = d_slot(row, col);
    assert(w[t][i].0 == destinations(op)[i]);
    assert(accumulates(op) ==> spec_current_f(x.threads[t], destinations(op)[i]) is Ok);
    assert forall|j: int| 0 <= j < w[t].len() && j != i implies (#[trigger] w[t][j]).0.id
        != w[t][i].0.id by {
        assert(w[t][j].0 == destinations(op)[j]);
        assert(destinations(op)[j] != destinations(op)[i]);
    }
}

} // verus!
}
