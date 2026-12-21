//! Each contiguous CTA slice retains its own physical service witness.
use super::*;
use crate::model_proofs::geometry::core::*;

verus! {

pub open spec fn blocks(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    n: int,
) -> bool {
    &&& runs.len() == n * l.block[0]
    &&& forall|c: int|
        0 <= c < n ==> #[trigger] replay::block::returned(
            s,
            p,
            l,
            c,
            runs.subrange(c * l.block[0], c * l.block[0] + l.block[0]),
        )
}

pub open spec fn assembled(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
) -> bool {
    &&& blocks(s, p, l, runs, grid_ctas(l) as int)
    &&& runs.len() == grid_threads(l)
    &&& paired(runs, w, f)
}

pub(super) proof fn lemma_extend_blocks(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    added: Seq<Run>,
    c: int,
)
    requires
        grid_geometry(l),
        0 <= c < grid_ctas(l),
        blocks(s, p, l, runs, c),
        replay::block::returned(s, p, l, c, added),
    ensures
        blocks(s, p, l, runs + added, c + 1),
{
    let next = runs + added;
    let width = l.block[0] as int;
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(width, c, 1);
    assert(next.len() == (c + 1) * width);
    assert forall|j: int| 0 <= j < c + 1 implies #[trigger] replay::block::returned(
        s,
        p,
        l,
        j,
        next.subrange(j * width, j * width + width),
    ) by {
        let start = j * width;
        if j < c {
            vstd::arithmetic::mul::lemma_mul_inequality(0, j, width);
            vstd::arithmetic::mul::lemma_mul_inequality(j + 1, c, width);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(width, j, 1);
            assert(next.subrange(start, start + width) =~= runs.subrange(start, start + width));
            assert(replay::block::returned(s, p, l, j, runs.subrange(start, start + width)));
        } else {
            assert(j == c);
            assert(next.subrange(start, start + width) =~= added);
        }
    }
}

pub(in crate::scalar) fn collect(guide: &mut Guide, k: &Prepared) -> (out: Result<Ledger, Error>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        k.threads == grid_threads(&k.launch),
        static_vectors(&k.contract),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        out is Ok ==> exists|runs: Seq<Run>| #[trigger]
            assembled(
                &k.contract,
                &k.program,
                &k.launch,
                runs,
                out->Ok_0.writes@,
                out->Ok_0.values@,
            ),
{
    let mut ledger = Ledger { writes: Vec::new(), values: Vec::new() };
    let ghost mut runs = Seq::<Run>::empty();
    let mut remaining = k.fetch_limit;
    let mut used_rows = 0u64;
    let mut c = 0u64;
    let mut start = 0u64;
    while start < k.threads
        invariant
            grid_geometry(&k.launch),
            k.launch.block[0] % 32 == 0,
            c <= grid_ctas(&k.launch),
            start == runs.len() <= k.threads == grid_threads(&k.launch),
            static_vectors(&k.contract),
            k.module.lines@ == kernel_lines(&k.program),
            k.jumps.bound(k.module.lines@),
            guide.sound(&k.contract),
            paired(runs, ledger.writes@, ledger.values@),
            blocks(&k.contract, &k.program, &k.launch, runs, c as int),
        decreases k.threads - start,
    {
        proof {
            assert(c < grid_ctas(&k.launch));
            lemma_grid_index(&k.launch, c as nat, (k.launch.block[0] - 1) as nat);
        }
        let batch = match replay::block::replay(guide, k, c, &mut remaining, &mut used_rows) {
            Ok(r) => r,
            Err((g, stop)) => return Err(Error::Replay { thread: start + g as u64 * 32, stop }),
        };
        let ghost part = batch@;
        record(&mut ledger, batch, start, Ghost(runs))?;
        proof {
            lemma_extend_blocks(&k.contract, &k.program, &k.launch, runs, part, c as int);
            runs = runs + part;
        }
        c += 1;
        start += k.launch.block[0] as u64;
    }
    proof {
        if c < grid_ctas(&k.launch) {
            lemma_grid_index(&k.launch, c as nat, 0);
        }
    }
    let result: Result<Ledger, Error> = Ok(ledger);
    assert(assembled(
        &k.contract,
        &k.program,
        &k.launch,
        runs,
        result->Ok_0.writes@,
        result->Ok_0.values@,
    ));
    result
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{freeze_launch, freeze_program, freeze_spec};
    use verikernel_model::{
        ir::*,
        launch::{DimExpr, TargetArch},
    };

    #[test]
    fn grid_charges_every_terminal_fetch_including_the_last_warp() {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 64;
        l.grid[0] = DimExpr::Const { val: 2 };
        let p = program(vec![KernelInst::ReadSpecial {
            dst_r: Reg32 { id: 0 },
            reg: SpecialReg::TidX,
        }]);
        let mut k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        assert_eq!(k.fetch_limit, 256);
        let mut fuel = k.fetch_limit;
        let mut used_rows = 0;
        let mut guide = Guide::empty();
        for c in 0..2 {
            let runs = replay::block::replay(&mut guide, &k, c, &mut fuel, &mut used_rows).unwrap();
            assert_eq!(runs.len(), 64);
            assert!(runs.iter().all(|r| r.steps == 1));
            assert_eq!(fuel, (1 - c as usize) * 128);
        }
        k.fetch_limit -= 1;
        assert_eq!(
            collect(&mut guide, &k).err(),
            Some(Error::Replay {
                thread: 96,
                stop: Stop::Budget { pc: 1, steps: 1 }
            })
        );
    }
}
