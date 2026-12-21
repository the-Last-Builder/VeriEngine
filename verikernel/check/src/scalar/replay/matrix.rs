//! Issue one x4 instruction on a reached warp. Snapshot all provider rows
//! before writing any destination, including an aliased address register.
use super::fragments::{
    exchange, providers, rows,
    shared::{self, addresses, events, Key, Shared},
    transfer, values,
};
use super::{address, coverage, image, registers, Float, State};
use crate::scalar::float::packed::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{placement, CoreLaunch};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grouped::publication::*;
use verikernel_model::warp::{
    self,
    matrix::{self, values::*},
    rounds::*,
};
use verimath_check::graph::formula::*;
use verimath_model::opspec::{semantics::InputState, OpSpec};
use vstd::prelude::*;

verus! {

spec fn installed(
    a: &State,
    b: &State,
    row: Seq<Option<[Float; 2]>>,
    next: Seq<Option<[Float; 2]>>,
    data: &[[Float; 8]],
    j: int,
    inst: KernelInst,
) -> bool {
    &&& b.h_count == a.h_count
    &&& b.bank == a.bank && b.writes == a.writes && b.values == a.values
    &&& transfer::committed(&a.addr, &b.addr, row, next, data, j, inst)
}

fn install(
    lanes: &mut Vec<State>,
    pairs: &mut Vec<Vec<Option<[Float; 2]>>>,
    data: &[[Float; 8]],
    inst: &KernelInst,
) -> (ok: bool)
    requires
        old(lanes).len() == 32,
        old(pairs).len() == 32,
    ensures
        final(lanes).len() == 32,
        final(pairs).len() == 32,
        ok ==> forall|j: int|
            0 <= j < 32 ==> installed(
                &old(lanes)@[j],
                &final(lanes)@[j],
                old(pairs)@[j]@,
                (#[trigger] final(pairs)@[j])@,
                data,
                j,
                *inst,
            ),
{
    let mut i = 0usize;
    while i < 32
        invariant
            i <= 32,
            lanes.len() == 32,
            pairs.len() == 32,
            old(lanes).len() == 32,
            old(pairs).len() == 32,
            forall|j: int| i <= j < 32 ==> #[trigger] lanes@[j] == old(lanes)@[j],
            forall|j: int| i <= j < 32 ==> #[trigger] pairs@[j] == old(pairs)@[j],
            forall|j: int|
                0 <= j < i ==> installed(
                    &old(lanes)@[j],
                    &lanes@[j],
                    old(pairs)@[j]@,
                    (#[trigger] pairs@[j])@,
                    data,
                    j,
                    *inst,
                ),
        decreases 32 - i,
    {
        if !transfer::load_lane(&mut lanes[i].addr, &mut pairs[i], data, i, inst) {
            return false;
        }
        i += 1;
    }
    true
}

pub(super) closed spec fn issued(
    l: &CoreLaunch,
    a: Seq<State>,
    b: Seq<State>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    before: &Shared,
    after: &Shared,
    k: usize,
    inst: KernelInst,
    keys: Seq<Key>,
    data: &[[Float; 8]],
) -> bool {
    let line = FlatPtxLine::Inst { inst };
    let read = inst is LdMatrixX4B16;
    &&& placement::matrix::address(line) matches Some(addr) && providers::collected(
        l,
        a,
        addr,
        keys,
    )
    &&& shared::transfer(before.view(), after.view(), keys, data@, k, read)
    &&& b.len() == 32 && bank.len() == 32 && next.len() == 32
    &&& if read {
        forall|j: int|
            0 <= j < 32 ==> installed(&a[j], &b[j], bank[j]@, (#[trigger] next[j])@, data, j, inst)
    } else {
        &&& a == b && bank@ == next@
        &&& transfer::gathered(bank, inst, data@)
    }
}

pub(super) closed spec fn transfer(
    l: &CoreLaunch,
    a: Seq<State>,
    b: Seq<State>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    before: &Shared,
    after: &Shared,
    k: usize,
    inst: KernelInst,
    keys: Seq<Key>,
) -> bool {
    exists|data: &[[Float; 8]]| #[trigger]
        issued(l, a, b, bank, next, before, after, k, inst, keys, data)
}

/// On refusal the caller discards the CTA, including any partial installation.
pub(super) fn advance(
    l: &CoreLaunch,
    lanes: &mut Vec<State>,
    pairs: &mut Vec<Vec<Option<[Float; 2]>>>,
    shared: &mut Shared,
    k: usize,
    inst: &KernelInst,
) -> (out: Option<Vec<Key>>)
    requires
        old(shared).valid(),
    ensures
        final(shared).valid(),
        out is Some ==> final(lanes).len() == 32 && final(pairs).len() == 32,
        out is Some ==> (placement::matrix::address(FlatPtxLine::Inst { inst: *inst }) matches Some(
            addr,
        ) && providers::collected(l, old(lanes)@, addr, out->Some_0@)),
        out is Some ==> forall|bank: &[Vec<Option<[Float; 2]>>], next: &[Vec<Option<[Float; 2]>>]|
            bank@ == old(pairs)@ && next@ == final(pairs)@ ==> #[trigger] transfer(
                l,
                old(lanes)@,
                final(lanes)@,
                bank,
                next,
                old(shared),
                final(shared),
                k,
                *inst,
                out->Some_0@,
            ),
{
    let (addr, store) = match inst {
        KernelInst::StMatrixX4B16 { addr_r, .. } => (*addr_r, true),
        KernelInst::LdMatrixX4B16 { addr_r, .. } => (*addr_r, false),
        _ => return None,
    };
    let keys = providers::collect(l, lanes, addr)?;
    if pairs.len() != 32 {
        return None;
    }
    let data = if store {
        let src = pairs.as_slice();
        let rows = transfer::store_rows(src, inst)?;
        proof {
            assert forall|bank: &[Vec<Option<[Float; 2]>>]|
                bank@ == src@ implies #[trigger] transfer::gathered(bank, *inst, rows@) by {
                if let KernelInst::StMatrixX4B16 { vals_r4, trans, .. } = *inst {
                    assert forall|j: int| 0 <= j < 32 implies exchange::store_gather(
                        bank,
                        vals_r4,
                        trans,
                        j,
                        #[trigger] rows@[j],
                    ) by {
                        assert(exchange::store_gather(src, vals_r4, trans, j, rows@[j]));
                    }
                }
            }
        }
        if !shared.store(&keys, &rows, k) {
            return None;
        }
        rows
    } else {
        shared.load(&keys, k)?
    };
    let data = data.as_slice();
    if !store && !install(lanes, pairs, data, inst) {
        return None;
    }
    proof {
        assert forall|bank: &[Vec<Option<[Float; 2]>>], next: &[Vec<Option<[Float; 2]>>]|
            bank@ == old(pairs)@ && next@ == pairs@ implies #[trigger] transfer(
            l,
            old(lanes)@,
            lanes@,
            bank,
            next,
            old(shared),
            shared,
            k,
            *inst,
            keys@,
        ) by {
            if store {
                assert(transfer::gathered(bank, *inst, data@));
            } else {
                assert forall|j: int| 0 <= j < 32 implies installed(
                    &old(lanes)@[j],
                    &lanes@[j],
                    bank[j]@,
                    (#[trigger] next[j])@,
                    data,
                    j,
                    *inst,
                ) by {
                    assert(next[j] == pairs@[j]);
                }
            }
            assert(issued(
                l,
                old(lanes)@,
                lanes@,
                bank,
                next,
                old(shared),
                shared,
                k,
                *inst,
                keys@,
                data,
            ));
        }
    }
    Some(keys)
}

/// Instantiate the relative row keys at this placement. In particular the
/// attempted footprint is independent of whether any shared values are visible.
proof fn lemma_rows(
    s: &OpSpec,
    l: &CoreLaunch,
    p: placement::Placement,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    a: Seq<State>,
    addr: Reg32,
    store: bool,
    keys: Seq<Key>,
) -> (r: matrix::SharedRange)
    requires
        providers::collected(l, a, addr, keys),
        rows::layout(keys, store),
        placement::admissible(l, p),
        full(pre),
        contexts.len() == 32,
        forall|j: int|
            0 <= j < 32 ==> #[trigger] address::placed(
                s,
                l,
                p,
                &a[j].addr,
                contexts[j],
                pre.threads[j],
            ),
    ensures
        a.len() == 32,
        placement::binding(l, p, keys[0].0) == Some(r),
        matrix::valid_rows(r, pre, addr),
        store ==> matrix::disjoint_rows(matrix::rows(pre, addr)),
        addresses::located(l, p, keys),
        addresses::addrs(l, p, keys) == matrix::rows(pre, addr),
{
    let r = providers::lemma_layout(s, l, p, contexts, pre, a, addr, store, keys);
    assert forall|j: int| 0 <= j < 32 implies addresses::valid(l, p, #[trigger] keys[j]) by {
        assert(providers::provided(l, &a[j], addr, keys[j]));
        assert(address::placed(s, l, p, &a[j].addr, contexts[j], pre.threads[j]));
    }
    assert(addresses::addrs(l, p, keys) =~= matrix::rows(pre, addr));
    r
}

proof fn lemma_frame(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    p: placement::Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shared: Map<int, u16>,
    r: matrix::SharedRange,
    t: matrix::Transfer,
    inst: KernelInst,
    a: Seq<State>,
    b: Seq<State>,
)
    requires
        matrix::matrix_step(lines, contexts, r, pre, shared) == Some(t),
        warp::warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst { inst }),
        inst is StMatrixX4B16 || inst is LdMatrixX4B16,
        inst is StMatrixX4B16 ==> a == b,
        forall|j: int|
            0 <= j < 32 ==> #[trigger] address::placed(
                s,
                l,
                p,
                &a[j].addr,
                contexts[j],
                pre.threads[j],
            ),
        forall|j: int|
            0 <= j < 32 ==> (#[trigger] a[j]).represents(
                s,
                inp,
                contexts[j],
                pre.threads[j],
                pre.ideals[j],
                pre.traces[j],
            ),
        inst is LdMatrixX4B16 ==> forall|j: int|
            0 <= j < 32 ==> {
                let y = #[trigger] b[j];
                &&& y.h_count == a[j].h_count
                &&& y.bank == a[j].bank && y.writes == a[j].writes && y.values == a[j].values
                &&& address::placed(s, l, p, &y.addr, contexts[j], t.warp.threads[j])
            },
    ensures
        forall|j: int|
            0 <= j < 32 ==> #[trigger] address::placed(
                s,
                l,
                p,
                &b[j].addr,
                contexts[j],
                t.warp.threads[j],
            ),
        forall|j: int|
            0 <= j < 32 ==> {
                let post = #[trigger] t.warp.threads[j];
                &&& post.pc == pre.threads[0].pc + 1 && spec_state_well_formed(post)
                &&& b[j].represents(s, inp, contexts[j], post, t.warp.ideals[j], t.warp.traces[j])
            },
{
    hide(matrix::matrix_step);
    hide(spec_state_well_formed);
    hide(registers::represented);
    hide(image::represented);
    hide(coverage::tracking);
    let w = t.warp;
    assert forall|j: int| 0 <= j < 32 implies {
        let post = #[trigger] w.threads[j];
        &&& post.pc == pre.threads[0].pc + 1 && spec_state_well_formed(post)
        &&& address::placed(s, l, p, &b[j].addr, contexts[j], post)
        &&& b[j].represents(s, inp, contexts[j], post, w.ideals[j], w.traces[j])
    } by {
        let x = pre.threads[j];
        let y = w.threads[j];
        assert(x.pc == pre.threads[0].pc);
        match inst {
            KernelInst::LdMatrixX4B16 { addr_r, dst_r4, trans } => {
                crate::model_proofs::warp_matrix::matrix::lemma_load_word(
                    lines,
                    contexts,
                    r,
                    pre,
                    shared,
                    t,
                    addr_r,
                    dst_r4,
                    trans,
                    j,
                    0,
                );
            },
            KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => {
                crate::model_proofs::warp_matrix::matrix::lemma_store_frame(
                    lines,
                    contexts,
                    r,
                    pre,
                    shared,
                    t,
                    addr_r,
                    vals_r4,
                    trans,
                );
                assert(y == spec_with_pc(x, x.pc + 1));
                assert(spec_state_well_formed(y)) by {
                    reveal(spec_state_well_formed);
                }
                assert(address::placed(s, l, p, &a[j].addr, contexts[j], x));
                address::lemma_frame(s, &a[j].addr, contexts[j], x, y);
            },
            _ => {},
        }
        assert(a[j].represents(s, inp, contexts[j], x, pre.ideals[j], pre.traces[j]));
        assert(address::placed(s, l, p, &b[j].addr, contexts[j], y));
        registers::lemma_frame(a[j].bank@, old_at(s, inp), x, pre.ideals[j], y, w.ideals[j]);
        image::lemma_frame(
            s,
            inp,
            contexts[j],
            x,
            pre.ideals[j],
            y,
            w.ideals[j],
            a[j].writes@,
            a[j].values@,
        );
    }
}

pub(super) open spec fn effect(
    l: &CoreLaunch,
    p: placement::Placement,
    line: FlatPtxLine,
    keys: Seq<Key>,
    e: Access,
) -> bool {
    let area = matrix::footprint(addresses::addrs(l, p, keys));
    &&& addresses::located(l, p, keys)
    &&& match line {
        FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { .. } } => {
            e.reads == area && e.writes.dom() == Set::empty()
        },
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } } => {
            e.reads == Set::empty() && e.writes.dom() == area
        },
        _ => false,
    }
}

/// The same transfer witnesses the placed instruction and the newly recorded
/// issue. The incoming image is the one published *before* generation k.
pub(super) proof fn lemma_step(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    p: placement::Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    v: MatrixValues,
    a: Seq<State>,
    b: Seq<State>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    before: &Shared,
    after: &Shared,
    seen: Map<Issue, Access>,
    i: Issue,
    k: usize,
    inst: KernelInst,
    keys: Seq<Key>,
) -> (t: ValueTransfer)
    requires
        transfer(l, a, b, bank, next, before, after, k, inst, keys),
        placement::admissible(l, p),
        participants(contexts),
        contexts[0].target_arch == l.target_arch,
        warp::warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst { inst }),
        values::represents(bank, pre, v.packed, old_at(s, inp)),
        v.shared == ideals(seen, k as nat),
        events::represents(l, p, before.view(), seen, k, old_at(s, inp)),
        !seen.dom().contains(i),
        forall|j: int|
            0 <= j < 32 ==> #[trigger] address::placed(
                s,
                l,
                p,
                &a[j].addr,
                contexts[j],
                pre.threads[j],
            ),
        forall|j: int|
            0 <= j < 32 ==> (#[trigger] a[j]).represents(
                s,
                inp,
                contexts[j],
                pre.threads[j],
                pre.ideals[j],
                pre.traces[j],
            ),
    ensures
        placement::matrix::step(l, p, lines, contexts, pre, bits(seen, k as nat), v) == Some(t),
        clear(seen, k as nat, footprint_at(inst, pre).0, footprint_at(inst, pre).1),
        effect(
            l,
            p,
            FlatPtxLine::Inst { inst },
            keys,
            record(k as nat, t.physical, t.values.shared),
        ),
        events::represents(
            l,
            p,
            after.view(),
            seen.insert(i, record(k as nat, t.physical, t.values.shared)),
            k,
            old_at(s, inp),
        ),
        b.len() == 32 && next.len() == 32,
        full(t.physical.warp),
        values::represents(next, t.physical.warp, t.values.packed, old_at(s, inp)),
        forall|j: int|
            0 <= j < 32 ==> #[trigger] address::placed(
                s,
                l,
                p,
                &b[j].addr,
                contexts[j],
                t.physical.warp.threads[j],
            ),
        forall|j: int|
            0 <= j < 32 ==> {
                let w = t.physical.warp;
                let post = #[trigger] t.physical.warp.threads[j];
                &&& post.pc == pre.threads[0].pc + 1 && spec_state_well_formed(post)
                &&& b[j].represents(s, inp, contexts[j], post, w.ideals[j], w.traces[j])
            },
{
    hide(placement::admissible);
    hide(placement::matrix::step);
    hide(matrix::matrix_step);
    hide(matrix_value_step);
    hide(events::represents);
    hide(spec_state_well_formed);
    hide(State::represents);
    hide(address::placed);
    hide(values::represents);
    hide(bf16_models);
    hide(transfer::gathered);
    hide(providers::collected);
    assert(full(pre)) by {
        reveal(values::represents);
    }
    let data = choose|data: &[[Float; 8]]| #[trigger]
        issued(l, a, b, bank, next, before, after, k, inst, keys, data);
    let read = inst is LdMatrixX4B16;
    let addr = placement::matrix::address(FlatPtxLine::Inst { inst })->Some_0;
    let at = old_at(s, inp);
    let shared = bits(seen, k as nat);
    let r = lemma_rows(s, l, p, contexts, pre, a, addr, !read, keys);
    events::lemma_valid(l, p, before.view(), seen, k, at);
    events::lemma_clear(l, p, before.view(), seen, k, at, keys, read);
    let t = match inst {
        KernelInst::StMatrixX4B16 { vals_r4, trans, .. } => {
            let t = transfer::lemma_store(
                lines,
                contexts,
                r,
                pre,
                shared,
                v,
                addr,
                vals_r4,
                trans,
                bank,
                data,
                at,
            );
            crate::model_proofs::warp_matrix::matrix::lemma_store_frame(
                lines,
                contexts,
                r,
                pre,
                shared,
                t.physical,
                addr,
                vals_r4,
                trans,
            );
            assert(values::represents(next, t.physical.warp, t.values.packed, at)) by {
                reveal(values::represents);
            }
            let e = record(k as nat, t.physical, t.values.shared);
            assert forall|j: int, col: int| 0 <= j < 32 && 0 <= col < 8 implies {
                let x = addresses::base(l, p, keys[j]) + 2 * col;
                &&& bf16_models(#[trigger] data[j][col], at, e.writes[x].0, e.writes[x].1)
            } by {
                let x = matrix::rows(pre, addr)[j] + 2 * col;
                assert(matrix::rows(pre, addr)[j] == addresses::base(l, p, keys[j]));
                assert(t.physical.writes.contains(x));
                assert(exchange::shared_cell(
                    t.physical.shared,
                    t.values.shared,
                    x,
                    data[j][col],
                    at,
                ));
            }
            t
        },
        KernelInst::LdMatrixX4B16 { dst_r4, trans, .. } => {
            events::lemma_load(l, p, before.view(), seen, k, at, keys, after.view(), data@);
            assert forall|j: int, col: int|
                0 <= j < 32 && 0 <= col < 8 implies exchange::shared_cell(
                shared,
                v.shared,
                matrix::rows(pre, addr)[j] + 2 * col,
                #[trigger] data[j][col],
                at,
            ) by {
                assert(matrix::rows(pre, addr)[j] == addresses::base(l, p, keys[j]));
            }
            let src = a.map_values(|x: State| x.addr);
            let dst = b.map_values(|x: State| x.addr);
            assert forall|j: int| #![trigger src[j]] 0 <= j < 32 implies address::placed(
                s,
                l,
                p,
                &src[j],
                contexts[j],
                pre.threads[j],
            ) by {
                assert(address::placed(s, l, p, &a[j].addr, contexts[j], pre.threads[j]));
            }
            assert forall|j: int| 0 <= j < 32 implies transfer::committed(
                &src[j],
                &dst[j],
                bank[j]@,
                (#[trigger] next[j])@,
                data,
                j,
                inst,
            ) by {
                assert(installed(&a[j], &b[j], bank[j]@, next[j]@, data, j, inst));
            }
            let t = transfer::lemma_load(
                s,
                l,
                p,
                lines,
                contexts,
                r,
                pre,
                shared,
                v,
                addr,
                dst_r4,
                trans,
                bank,
                data,
                at,
                src,
                dst,
                next,
            );
            crate::model_proofs::warp_matrix::matrix::lemma_load_word(
                lines,
                contexts,
                r,
                pre,
                shared,
                t.physical,
                addr,
                dst_r4,
                trans,
                0,
                0,
            );
            assert forall|j: int| 0 <= j < 32 implies {
                let y = #[trigger] b[j];
                &&& y.h_count == a[j].h_count
                &&& y.bank == a[j].bank && y.writes == a[j].writes && y.values == a[j].values
                &&& address::placed(s, l, p, &y.addr, contexts[j], t.physical.warp.threads[j])
            } by {
                assert(dst[j] == b[j].addr);
                assert(installed(&a[j], &b[j], bank[j]@, next[j]@, data, j, inst));
            }
            t
        },
        _ => {
            assert(false);
            arbitrary()
        },
    };
    crate::model_proofs::launch_placement::matrix::lemma_dispatch(
        l,
        p,
        lines,
        contexts,
        pre,
        shared,
        v,
        keys[0].0,
        r,
        t,
    );
    let e = record(k as nat, t.physical, t.values.shared);
    events::lemma_issue(l, p, before.view(), seen, k, at, keys, after.view(), data@, read, i, e);
    lemma_frame(s, inp, l, p, lines, contexts, pre, shared, r, t.physical, inst, a, b);
    t
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{address::shared as tags, float::immediate, tests::inputs};
    use verikernel_model::launch::{CoreSharedDecl, SharedElemKind, TargetArch};
    use verimath_check::numerics::affine;

    const BASE: Reg32 = Reg32 { id: 0 };
    const ADDR: Reg32 = Reg32 { id: 9 };

    fn store(trans: bool) -> KernelInst {
        KernelInst::StMatrixX4B16 {
            addr_r: ADDR,
            vals_r4: [7, 2, 4, 1].map(|id| Reg32 { id }),
            trans,
        }
    }

    fn load(trans: bool, last: Reg32) -> KernelInst {
        KernelInst::LdMatrixX4B16 {
            addr_r: ADDR,
            dst_r4: [Reg32 { id: 3 }, Reg32 { id: 6 }, Reg32 { id: 8 }, last],
            trans,
        }
    }

    fn row(l: &CoreLaunch, lane: &mut State, index: u32) {
        assert!(tags::step(
            l,
            &mut lane.addr,
            &KernelInst::AddU32 {
                dst_r: ADDR,
                lhs_r: BASE,
                rhs_u32: U32Operand::Imm { val: index * 16 },
            }
        ));
    }

    fn number(n: usize) -> Float {
        immediate((n as f32).to_bits()).unwrap()
    }

    struct Warp {
        l: CoreLaunch,
        lanes: Vec<State>,
        pairs: Vec<Vec<Option<[Float; 2]>>>,
        shared: Shared,
    }

    impl Warp {
        fn new() -> Self {
            let (_, mut l) = inputs(TargetArch::Sm90a);
            l.block[0] = 32;
            l.static_smem_bytes = 512;
            l.shared_regions = vec![CoreSharedDecl {
                region_id: 7,
                name: b"tile".to_vec(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 512,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            }];
            let mut lanes = Vec::new();
            let mut pairs = vec![vec![None; 10]; 32];
            for (i, bank) in pairs.iter_mut().enumerate() {
                let mut lane = State {
                    h_count: 0,
                    addr: address::empty(10, 0, 0),
                    bank: Vec::new(),
                    writes: Vec::new(),
                    values: Vec::new(),
                };
                assert!(tags::install_base(&l, &mut lane.addr, BASE, 7));
                row(&l, &mut lane, 31 - i as u32);
                for (pos, id) in [7, 2, 4, 1].into_iter().enumerate() {
                    assert!(tags::install_packed(&mut lane.addr, Reg32 { id }));
                    bank[id as usize] = Some([0, 1].map(|h| number(8 * i + 2 * pos + h)));
                }
                lanes.push(lane);
            }
            Self {
                l,
                lanes,
                pairs,
                shared: Shared::empty(),
            }
        }

        fn issue(&mut self, k: usize, inst: KernelInst) -> bool {
            self.issue_rows(k, inst).is_some()
        }

        fn issue_rows(&mut self, k: usize, inst: KernelInst) -> Option<Vec<Key>> {
            advance(
                &self.l,
                &mut self.lanes,
                &mut self.pairs,
                &mut self.shared,
                k,
                &inst,
            )
        }
    }

    #[test]
    fn round_trip_uses_pre_load_addresses_even_when_overwritten() {
        for trans in [false, true] {
            let mut w = Warp::new();
            let expected: Vec<_> = (0..32).rev().map(|i| (7, 16 * i)).collect();
            assert_eq!(w.issue_rows(0, store(trans)).unwrap(), expected);
            assert_eq!(w.issue_rows(1, load(trans, ADDR)).unwrap(), expected);
            for (i, bank) in w.pairs.iter().enumerate() {
                for (pos, id) in [3, 6, 8, 9].into_iter().enumerate() {
                    for (h, x) in bank[id].unwrap().into_iter().enumerate() {
                        assert!(affine::equivalent(
                            x.ideal,
                            number(8 * i + 2 * pos + h).ideal
                        ));
                    }
                }
            }
            assert!(!w.issue(2, load(trans, ADDR)));
        }
    }

    #[test]
    fn repeated_readers_follow_the_selected_provider_and_exclude_a_writer() {
        let mut w = Warp::new();
        assert!(w.issue(0, store(false)));
        for lane in &mut w.lanes {
            row(&w.l, lane, 31);
        }
        for _ in 0..2 {
            assert_eq!(
                w.issue_rows(1, load(false, Reg32 { id: 5 })).unwrap(),
                [(7, 496); 32]
            );
        }
        for (i, bank) in w.pairs.iter().enumerate() {
            for id in [3, 6, 8, 5] {
                for (h, x) in bank[id].unwrap().into_iter().enumerate() {
                    assert!(affine::equivalent(x.ideal, number(8 * (i % 4) + h).ideal));
                }
            }
        }
        for (i, lane) in w.lanes.iter_mut().enumerate() {
            row(&w.l, lane, 31 - i as u32);
        }
        assert!(!w.issue(1, store(false)));
    }

    #[test]
    fn staged_writes_and_missing_sources_are_not_readable() {
        let mut w = Warp::new();
        assert!(w.issue(0, store(false)));
        assert!(!w.issue(0, load(false, ADDR)));
        let mut w = Warp::new();
        assert!(w.issue(0, store(false)));
        assert!(!w.issue(0, store(false)));
        assert!(!Warp::new().issue(1, load(false, ADDR)));
        let mut w = Warp::new();
        w.pairs[31][1] = None;
        assert!(!w.issue(0, store(false)));
    }

    #[test]
    fn store_refuses_overlapping_providers_and_mixed_symbols_before_staging() {
        let mut w = Warp::new();
        row(&w.l, &mut w.lanes[31], 31);
        assert!(!w.issue(0, store(false)));
        w.l.shared_regions.push(CoreSharedDecl {
            region_id: 91,
            name: b"second".to_vec(),
            align_bytes: 16,
            elem_bytes: 1,
            count: 512,
            is_extern: false,
            elem_kind: SharedElemKind::B8,
        });
        w.l.static_smem_bytes = 1024;
        assert!(tags::install_base(&w.l, &mut w.lanes[31].addr, ADDR, 91));
        assert!(!w.issue(0, store(false)));
        row(&w.l, &mut w.lanes[31], 0);
        assert!(w.issue(0, store(false)));
        for lane in &mut w.lanes {
            assert!(tags::install_base(&w.l, &mut lane.addr, BASE, 91));
        }
        for (i, lane) in w.lanes.iter_mut().enumerate() {
            row(&w.l, lane, i as u32);
        }
        assert!(w.issue(0, store(false)));
        assert!(tags::install_base(&w.l, &mut w.lanes[31].addr, ADDR, 7));
        assert!(!w.issue(1, load(false, ADDR)));
    }

    #[test]
    fn partial_warps_cannot_issue() {
        let mut w = Warp::new();
        w.lanes.pop();
        assert!(!w.issue(0, store(false)));
        let mut w = Warp::new();
        assert!(w.issue(0, store(false)));
        w.pairs.pop();
        assert!(!w.issue(1, load(false, ADDR)));
    }
}
