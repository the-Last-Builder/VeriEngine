//! Replay in launch order. Only the sparse store image survives each thread;
//! the corresponding ordered sequence of returned runs is a proof witness.
use super::replay::{self, Run, Stop};
use super::{coverage, float::Float, guidance::Guide, Prepared};
use verikernel_model::geometry::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

pub mod block;
pub mod group;

verus! {

pub struct Ledger {
    pub writes: Vec<Cell>,
    pub values: Vec<Float>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Replay { thread: u64, stop: Stop },
    Collision { thread: u64, cell: Cell },
    Inconsistent { thread: u64 },
}

pub open spec fn collision(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    cell: Cell,
    thread: nat,
) -> bool {
    &&& thread < grid_threads(l)
    &&& exists|r: Run| #[trigger]
        r.returned(s, p, l, thread_coords(l, thread)) && r.writes@.contains(cell)
    &&& exists|t: nat, r: Run|
        t < thread && #[trigger] r.returned(s, p, l, thread_coords(l, t)) && r.writes@.contains(
            cell,
        )
}

pub open spec fn in_order(runs: Seq<Run>) -> (Seq<Cell>, Seq<Float>)
    decreases runs.len(),
{
    if runs.len() == 0 {
        (Seq::empty(), Seq::empty())
    } else {
        let (w, f) = in_order(runs.drop_last());
        (w + runs.last().writes@, f + runs.last().values@)
    }
}

pub open spec fn cross_disjoint(runs: Seq<Run>) -> bool {
    forall|t: int, u: int, c: Cell|
        0 <= t < u < runs.len() && (#[trigger] runs[t].writes@.contains(c)) ==> !(
        #[trigger] runs[u].writes@.contains(c))
}

pub open spec fn membership(runs: Seq<Run>, w: Seq<Cell>) -> bool {
    forall|c: Cell| #[trigger]
        w.contains(c) <==> exists|t: int|
            0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(c)
}

pub open spec fn supplied(runs: Seq<Run>, c: Cell, x: Float) -> bool {
    exists|t: int, i: int|
        0 <= t < runs.len() && 0 <= i < runs[t].writes@.len() && i < runs[t].values@.len()
            && #[trigger] runs[t].writes@[i] == c && runs[t].values@[i] == x
}

pub open spec fn locally_unique(runs: Seq<Run>) -> bool {
    forall|t: int| 0 <= t < runs.len() ==> #[trigger] runs[t].writes@.no_duplicates()
}

/// Pure ledger facts, independent of the kind of replay that produced the runs.
pub open spec fn paired(runs: Seq<Run>, w: Seq<Cell>, f: Seq<Float>) -> bool {
    &&& in_order(runs) == (w, f)
    &&& w.len() == f.len()
    &&& forall|t: int|
        0 <= t < runs.len() ==> {
            let r = #[trigger] runs[t];
            r.writes@.len() == r.values@.len()
        }
    &&& cross_disjoint(runs)
    &&& membership(runs, w)
    &&& forall|j: int| 0 <= j < w.len() ==> supplied(runs, #[trigger] w[j], f[j])
    &&& locally_unique(runs) ==> w.no_duplicates()
}

pub open spec fn prefix(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
) -> bool {
    &&& paired(runs, w, f)
    &&& forall|t: int|
        0 <= t < runs.len() ==> (#[trigger] runs[t]).returned(s, p, l, thread_coords(l, t as nat))
}

pub open spec fn joined(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
) -> bool {
    runs.len() == grid_threads(l) && prefix(s, p, l, runs, w, f)
}

// Compare against earlier threads only. A repeated store within a thread is
// handled by replay, not evidence of a collision with another thread.
fn overlap(w: &Vec<Cell>, local: &Vec<Cell>) -> (out: Option<Cell>)
    ensures
        out is Some ==> w@.contains(out->Some_0) && local@.contains(out->Some_0),
        out is None ==> forall|c: Cell| #[trigger] local@.contains(c) ==> !w@.contains(c),
{
    if w.is_empty() {
        return None;
    }
    let mut i = 0;
    while i < local.len()
        invariant
            i <= local.len(),
            forall|j: int| 0 <= j < i ==> !w@.contains(#[trigger] local@[j]),
        decreases local.len() - i,
    {
        let c = local[i];
        if coverage::contains(w, c) {
            return Some(c);
        }
        i += 1;
    }
    None
}

proof fn lemma_unique(w: Seq<Cell>, local: Seq<Cell>)
    requires
        w.no_duplicates(),
        local.no_duplicates(),
        forall|c: Cell| #[trigger] local.contains(c) ==> !w.contains(c),
    ensures
        (w + local).no_duplicates(),
{
    let all = w + local;
    assert forall|i: int, j: int|
        0 <= i < all.len() && 0 <= j < all.len() && i != j implies #[trigger] all[i]
        != #[trigger] all[j] by {
        if i < w.len() {
            assert(w[i] == all[i]);
            assert(w.contains(all[i]));
        } else {
            assert(local[i - w.len()] == all[i]);
            assert(local.contains(all[i]));
        }
        if j < w.len() {
            assert(w[j] == all[j]);
            assert(w.contains(all[j]));
        } else {
            assert(local[j - w.len()] == all[j]);
            assert(local.contains(all[j]));
        }
    }
}

proof fn lemma_extend(runs: Seq<Run>, w: Seq<Cell>, f: Seq<Float>, r: Run)
    requires
        paired(runs, w, f),
        r.writes@.len() == r.values@.len(),
        forall|c: Cell| #[trigger] r.writes@.contains(c) ==> !w.contains(c),
    ensures
        paired(runs.push(r), w + r.writes@, f + r.values@),
{
    let next = runs.push(r);
    let all = w + r.writes@;
    let values = f + r.values@;
    assert(next.drop_last() =~= runs);
    assert(next.last() == r);
    assert(in_order(next) == (all, values));
    assert(all.len() == values.len());
    assert forall|t: int| 0 <= t < next.len() implies {
        let a = #[trigger] next[t];
        a.writes@.len() == a.values@.len()
    } by {
        if t < runs.len() {
            assert(next[t] == runs[t]);
        } else {
            assert(next[t] == r);
        }
    }
    assert forall|t: int, u: int, c: Cell|
        0 <= t < u < next.len() && (#[trigger] next[t].writes@.contains(c)) implies !(
    #[trigger] next[u].writes@.contains(c)) by {
        assert(runs[t].writes@.contains(c));
        if u == runs.len() {
            assert(w.contains(c));
        } else {
            assert(next[u] == runs[u]);
        }
    }
    assert(cross_disjoint(next));
    assert forall|c: Cell| #[trigger]
        all.contains(c) <==> exists|t: int|
            0 <= t < next.len() && #[trigger] next[t].writes@.contains(c) by {
        vstd::seq_lib::lemma_seq_concat_contains_all_elements(w, r.writes@, c);
        if w.contains(c) {
            let t = choose|t: int| 0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(c);
            assert(next[t].writes@.contains(c));
        } else if r.writes@.contains(c) {
            assert(next[runs.len() as int].writes@.contains(c));
        } else {
            assert forall|t: int| 0 <= t < next.len() implies !(#[trigger] next[t].writes@.contains(
                c,
            )) by {
                if t < runs.len() {
                    assert(!runs[t].writes@.contains(c));
                }
            }
        }
    }
    assert(membership(next, all));
    assert forall|j: int| 0 <= j < all.len() implies supplied(
        next,
        #[trigger] all[j],
        values[j],
    ) by {
        if j < w.len() {
            assert(all[j] == w[j]);
            let (t, i) = choose|t: int, i: int|
                0 <= t < runs.len() && 0 <= i < runs[t].writes@.len() && i < runs[t].values@.len()
                    && #[trigger] runs[t].writes@[i] == w[j] && runs[t].values@[i] == f[j];
            assert(next[t].writes@[i] == all[j]);
        } else {
            let i = j - w.len();
            assert(next[runs.len() as int].writes@[i] == all[j]);
            assert(next[runs.len() as int].values@[i] == values[j]);
        }
    }
    if locally_unique(next) {
        assert forall|t: int|
            0 <= t < runs.len() implies #[trigger] runs[t].writes@.no_duplicates() by {
            assert(next[t].writes@.no_duplicates());
        }
        assert(next[runs.len() as int].writes@.no_duplicates());
        lemma_unique(w, r.writes@);
    }
    assert(locally_unique(next) ==> all.no_duplicates());
}

impl Ledger {
    /// Check only cross-run aliases. Move the first nonempty image without copying it.
    fn append(&mut self, r: Run) -> (out: Option<Cell>)
        requires
            old(self).writes@.len() == old(self).values@.len(),
        ensures
            out is Some ==> old(self).writes@.contains(out->Some_0) && r.writes@.contains(
                out->Some_0,
            ),
            out is None ==> {
                &&& final(self).writes@ == old(self).writes@ + r.writes@
                &&& final(self).values@ == old(self).values@ + r.values@
                &&& forall|c: Cell| #[trigger]
                    r.writes@.contains(c) ==> !old(self).writes@.contains(c)
            },
    {
        if let Some(c) = overlap(&self.writes, &r.writes) {
            return Some(c);
        }
        if self.writes.is_empty() {
            assert(self.writes@ + r.writes@ =~= r.writes@);
            assert(self.values@ + r.values@ =~= r.values@);
            *self = Ledger { writes: r.writes, values: r.values };
        } else {
            let mut part = r;
            self.writes.append(&mut part.writes);
            self.values.append(&mut part.values);
        }
        None
    }
}

// Consume the runs in physical thread order, retaining the original batch only in proof.
fn record(
    ledger: &mut Ledger,
    mut batch: Vec<Run>,
    start: u64,
    Ghost(runs): Ghost<Seq<Run>>,
) -> (out: Result<(), Error>)
    requires
        paired(runs, old(ledger).writes@, old(ledger).values@),
        start + batch@.len() <= u64::MAX,
        forall|i: int|
            0 <= i < batch@.len() ==> (#[trigger] batch@[i]).writes@.len()
                == batch@[i].values@.len(),
    ensures
        out is Ok ==> paired(runs + batch@, final(ledger).writes@, final(ledger).values@),
{
    let ghost original = batch@;
    let n = batch.len();
    let mut i = 0usize;
    while i < n
        invariant
            i <= n,
            start + n <= u64::MAX,
            batch@.len() == original.len() == n,
            forall|j: int| i <= j < n ==> #[trigger] batch@[j] == original[j],
            forall|j: int|
                0 <= j < n ==> (#[trigger] original[j]).writes@.len() == original[j].values@.len(),
            paired(runs + original.take(i as int), ledger.writes@, ledger.values@),
        decreases n - i,
    {
        let mut row = Run { steps: 0, writes: Vec::new(), values: Vec::new() };
        core::mem::swap(&mut row, &mut batch[i]);
        let ghost prev = (ledger.writes@, ledger.values@);
        if let Some(cell) = ledger.append(row) {
            return Err(Error::Collision { thread: start + i as u64, cell });
        }
        proof {
            let prefix = runs + original.take(i as int);
            lemma_extend(prefix, prev.0, prev.1, original[i as int]);
            assert(prefix.push(original[i as int]) =~= runs + original.take(i + 1));
        }
        i += 1;
    }
    assert(original.take(n as int) =~= original);
    Ok(())
}

pub(super) fn collect(guide: &mut Guide, k: &Prepared, threads: u64) -> (out: Result<Ledger, Error>)
    requires
        grid_geometry(&k.launch),
        threads == grid_threads(&k.launch),
        static_vectors(&k.contract),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> exists|runs: Seq<Run>| #[trigger]
            joined(&k.contract, &k.program, &k.launch, runs, out->Ok_0.writes@, out->Ok_0.values@),
        out matches Err(Error::Collision { thread, cell }) ==> collision(
            &k.contract,
            &k.program,
            &k.launch,
            cell,
            thread as nat,
        ),
        out matches Err(Error::Replay { thread, .. }) ==> thread < threads,
        out matches Err(Error::Inconsistent { thread }) ==> thread < threads,
{
    let mut ledger = Ledger { writes: Vec::new(), values: Vec::new() };
    let ghost mut runs = Seq::<Run>::empty();
    let mut remaining = k.fetch_limit;
    let mut thread = 0u64;
    while thread < threads
        invariant
            grid_geometry(&k.launch),
            thread == runs.len() <= threads == grid_threads(&k.launch),
            static_vectors(&k.contract),
            k.module.lines@ == kernel_lines(&k.program),
            k.jumps.bound(k.module.lines@),
            guide.sound(&k.contract),
            prefix(&k.contract, &k.program, &k.launch, runs, ledger.writes@, ledger.values@),
        decreases threads - thread,
    {
        let Some(coords) = replay::coordinates(&k.launch, thread) else {
            return Err(Error::Inconsistent { thread });
        };
        let r = match replay::replay(guide, k, coords, remaining) {
            Ok(r) => r,
            Err(stop) => return Err(Error::Replay { thread, stop }),
        };
        remaining -= r.steps + 1;
        if r.writes.len() != r.values.len() {
            return Err(Error::Inconsistent { thread });
        }
        let ghost row = r;
        let ghost prior = (ledger.writes@, ledger.values@);
        if let Some(cell) = ledger.append(r) {
            proof {
                let t = choose|t: int|
                    0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(cell);
                assert(runs[t].returned(
                    &k.contract,
                    &k.program,
                    &k.launch,
                    thread_coords(&k.launch, t as nat),
                ));
                assert(collision(&k.contract, &k.program, &k.launch, cell, thread as nat));
            }
            return Err(Error::Collision { thread, cell });
        }
        proof {
            lemma_extend(runs, prior.0, prior.1, row);
            let previous = runs;
            runs = runs.push(row);
            assert forall|t: int| 0 <= t < runs.len() implies (#[trigger] runs[t]).returned(
                &k.contract,
                &k.program,
                &k.launch,
                thread_coords(&k.launch, t as nat),
            ) by {
                if t < previous.len() {
                    assert(runs[t] == previous[t]);
                } else {
                    assert(runs[t] == row);
                }
            }
        }
        thread += 1;
    }
    let out: Result<Ledger, Error> = Ok(ledger);
    assert(joined(&k.contract, &k.program, &k.launch, runs, out->Ok_0.writes@, out->Ok_0.values@));
    out
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::ir::{
        KernelInst::{self, *},
        Reg32, Reg64, RegF32, SpecialReg, U32Operand,
    };
    use verikernel_model::launch::{DimExpr, TargetArch};
    use verimath_model::opspec::Extent;

    const R: Reg32 = Reg32 { id: 0 };
    const PTR: Reg64 = Reg64 { id: 0 };
    const OFFSET: Reg64 = Reg64 { id: 1 };
    const F: RegF32 = RegF32 { id: 0 };

    fn grid(insts: Vec<KernelInst>, ctas: u64, block: u32) -> Result<Ledger, Error> {
        let (mut s, mut l) = inputs(TargetArch::Sm90a);
        l.grid[0] = DimExpr::Const { val: ctas };
        l.block[0] = block;
        for b in &mut s.domain.buffers {
            b.shape[0] = Extent::Const { val: 2 };
        }
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&program(insts)).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        collect(&mut Guide::empty(), &k, k.threads)
    }

    fn indexed_copy() -> Vec<KernelInst> {
        vec![
            ReadSpecial {
                dst_r: R,
                reg: SpecialReg::TidX,
            },
            MulWideU32 {
                dst_rd: OFFSET,
                lhs_r: R,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
            LoadParamU64 {
                dst_rd: PTR,
                param_id: 0,
            },
            AddU64 {
                dst_rd: PTR,
                lhs_rd: PTR,
                rhs_rd: OFFSET,
            },
            LdGlobalF32 {
                dst_f: F,
                addr_rd: PTR,
            },
            LoadParamU64 {
                dst_rd: PTR,
                param_id: 1,
            },
            AddU64 {
                dst_rd: PTR,
                lhs_rd: PTR,
                rhs_rd: OFFSET,
            },
            StGlobalF32 {
                addr_rd: PTR,
                val_f: F,
            },
        ]
    }

    fn matrix_batch(threads: u32) -> Vec<Run> {
        (0..threads)
            .map(|lane| Run {
                steps: 1,
                writes: (0..4)
                    .map(|col| Cell {
                        buffer: 1,
                        index: col * threads + lane,
                    })
                    .collect(),
                values: (0..4)
                    .map(|col| {
                        crate::scalar::float::input(
                            Cell {
                                buffer: 0,
                                index: 4 * lane + col,
                            },
                            None,
                        )
                    })
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn multiwarp_batch_preserves_thread_and_store_order() {
        let mut ledger = Ledger {
            writes: vec![],
            values: vec![],
        };
        record(&mut ledger, matrix_batch(128), 0, Ghost::assume_new()).unwrap();
        assert_eq!(ledger.writes.len(), 512);
        assert_eq!(ledger.values.len(), 512);
        for i in 0..512 {
            let index = i as u32;
            assert_eq!(
                ledger.writes[i],
                Cell {
                    buffer: 1,
                    index: (index % 4) * 128 + index / 4
                }
            );
            assert_eq!(
                ledger.values[i].ideal.variable,
                Some(Cell { buffer: 0, index })
            );
        }
    }

    #[test]
    fn later_warp_collision_reports_global_thread() {
        let mut ledger = Ledger {
            writes: vec![],
            values: vec![],
        };
        let mut batch = matrix_batch(64);
        let cell = batch[7].writes[1];
        batch[45].writes[2] = cell;
        assert_eq!(
            record(&mut ledger, batch, 128, Ghost::assume_new()),
            Err(Error::Collision { thread: 173, cell })
        );
    }

    #[test]
    fn a_collision_does_not_refute_an_undefined_reference() {
        use crate::{verify, Pending, Verdict};
        let (mut s, mut l) = inputs(TargetArch::Sm120a);
        s.domain.buffers[1].shape[0] = Extent::Const { val: 2 };
        l.grid[0] = DimExpr::Const { val: 2 };
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(indexed_copy())).unwrap();
        let lb = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::Collision {
                thread: 1,
                cell: Cell {
                    buffer: 1,
                    index: 0
                }
            })
        ));
    }

    #[test]
    fn inout_needs_read_exclusion_not_just_unique_stores() {
        use crate::{verify, Pending, Verdict};
        use verimath_model::opspec::Access;
        let (mut s, mut l) = inputs(TargetArch::Sm90);
        for b in &mut s.domain.buffers {
            b.shape[0] = Extent::Const { val: 2 };
        }
        s.effects.access[1] = Access::InOut;
        l.block[0] = 2;
        let sb = freeze_spec(&s).unwrap();
        let pb = freeze_program(&program(indexed_copy())).unwrap();
        let lb = freeze_launch(&l).unwrap();
        assert!(matches!(
            verify(&sb, &pb, &lb, None).verdict,
            Verdict::Inconclusive(Pending::GridInOut { buffer: 1 })
        ));
    }

    #[test]
    fn pairs_store_cells_with_their_own_thread_values() {
        let ledger = grid(indexed_copy(), 1, 2).unwrap();
        assert_eq!(ledger.writes, [0, 1].map(|index| Cell { buffer: 1, index }));
        assert_eq!(ledger.values.len(), 2);
        for (index, x) in ledger.values.iter().enumerate() {
            assert_eq!(
                x.ideal.variable,
                Some(Cell {
                    buffer: 0,
                    index: index as u32
                })
            );
        }
    }

    #[test]
    fn repeated_tid_collides_at_the_first_thread_of_the_next_cta() {
        assert_eq!(
            grid(indexed_copy(), 2, 2).err(),
            Some(Error::Collision {
                thread: 2,
                cell: Cell {
                    buffer: 1,
                    index: 0
                }
            })
        );
    }

    #[test]
    fn preserves_the_first_stop_and_its_thread() {
        assert_eq!(
            grid(indexed_copy(), 2, 3).err(),
            Some(Error::Replay {
                thread: 2,
                stop: Stop::Address { pc: 3 }
            })
        );
        let unsupported = MinU32 {
            dst_r: R,
            lhs_r: R,
            rhs_r: R,
        };
        assert_eq!(
            grid(vec![unsupported], 1, 2).err(),
            Some(Error::Replay {
                thread: 0,
                stop: Stop::Unsupported { pc: 0 }
            })
        );
    }

    #[test]
    fn empty_local_images_contribute_no_stores() {
        let ledger = grid(
            vec![ReadSpecial {
                dst_r: R,
                reg: SpecialReg::TidX,
            }],
            2,
            3,
        )
        .unwrap();
        assert!(ledger.writes.is_empty());
        assert!(ledger.values.is_empty());
    }
}
