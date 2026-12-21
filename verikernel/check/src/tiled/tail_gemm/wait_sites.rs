//! Require converged SS updates to the same accumulator registers and
//! no other warp or warpgroup operations outside the recognized block.
use super::sites::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

fn position(lines: &[FlatPtxLine], limit: u32) -> (out: Option<usize>)
    ensures
        out is Some ==> out->Some_0 < lines@.len() && lines@[out->Some_0 as int] == (
        FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: limit } }),
{
    let mut i = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
        decreases lines@.len() - i,
    {
        if matches!(&lines[i],FlatPtxLine::Inst{inst:KernelInst::WgmmaWaitGroup{max_pending}} if *max_pending==limit) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn supported(line: &FlatPtxLine) -> (ok: bool)
    ensures
        ok ==> ordinary_site(*line),
{
    let FlatPtxLine::Inst { inst } = line else {
        return true;
    };
    !matches!(inst,KernelInst::WgmmaWaitGroup{..} | KernelInst::WgmmaCommitGroup |
        KernelInst::WgmmaMmaAsyncSsBf16{..}| KernelInst::WgmmaFence |KernelInst::WgmmaMmaAsyncRsBf16{..} | KernelInst::TmaStoreS2G{..} |
        KernelInst::BulkCommitGroup | KernelInst::BulkWaitGroup{..} |
        KernelInst::SetMaxNReg{..} | KernelInst::FenceProxyAsyncSharedCta |
        KernelInst::ShflSyncBflyF32{..} | KernelInst::LdMatrixX4B16{..} |
        KernelInst::StMatrixX4B16{..} | KernelInst::MmaSyncBf16M16N8K16{..})
}

pub open spec fn ring(lines: Seq<FlatPtxLine>, j: usize, k: usize) -> Ring {
    Ring { lines, j: j as nat, k: k as nat }
}

fn same_tile(l: &FlatPtxLine, first: &FlatPtxLine) -> (ok: bool)
    ensures
        ok ==> update(*l, *first),
{
    let FlatPtxLine::Inst {
        inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs: a, n_dim: m, scale_d: true, .. },
    } = l else {
        return false;
    };
    let FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs: b, n_dim: n, .. } } =
        first else {
        return false;
    };
    if m != n || a.len() != b.len() {
        return false;
    }
    let mut k = 0;
    while k < a.len()
        invariant
            k <= a@.len(),
            a@.len() == b@.len(),
            forall|i: int| 0 <= i < k ==> #[trigger] a@[i] == b@[i],
        decreases a@.len() - k,
    {
        if a[k].id != b[k].id {
            return false;
        }
        k += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

pub(super) fn scan(lines: &[FlatPtxLine]) -> (out: Option<(usize, usize)>)
    ensures
        out is Some ==> {
            let r = ring(lines@, out->Some_0.0, out->Some_0.1);
            r.valid() && r.scheduled()
        },
{
    let j = position(lines, 1)?;
    let k = position(lines, 0)?;
    if j < 5 || k < 4 || k - 4 != j {
        return None;
    }
    let ghost r = ring(lines@, j, k);
    let mut i = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            5 <= j,
            j + 4 == k,
            k < lines@.len(),
            r == ring(lines@, j, k),
            r.scheduled(),
            r.at(k as nat) == drain(),
            forall|x: nat| x < i ==> #[trigger] r.site(x),
        decreases lines@.len() - i,
    {
        let a = &lines[i];
        if i == j - 5 {
            if !matches!(a,FlatPtxLine::Inst{inst:KernelInst::WgmmaFence}) {
                return None;
            }
        } else if i == j - 3 || i == j - 1 || i == k - 1 {
            if !matches!(a,FlatPtxLine::Inst{inst:KernelInst::WgmmaCommitGroup}) {
                return None;
            }
        } else if i == j - 4 || i == j - 2 || i == j + 1 || i == j + 2 {
            if !same_tile(a, &lines[j - 4]) {
                return None;
            }
        } else if i != j && i != k && !supported(a) {
            return None;
        }
        proof {
            assert(r.site(i as nat));
        }
        i += 1;
    }
    Some((j, k))
}

} // verus!
