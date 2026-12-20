//! Strictly ordered store PCs count the exact prefix of completed issues.
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_pf_scalar_prefix(sites: Seq<PfScalarStoreSite>, pc: nat, k: int)
    requires
        0 <= k <= sites.len(),
        forall|i: int| 0 <= i < sites.len() ==> ((#[trigger] sites[i]).pc < pc <==> i < k),
    ensures
        pf_scalar_before(sites, pc) == k,
    decreases sites.len(),
{
    if sites.len() > 0 {
        let m = sites.len() - 1;
        let n = if k <= m {
            k
        } else {
            m
        };
        let prev = sites.drop_last();
        assert forall|i: int| 0 <= i < prev.len() implies ((#[trigger] prev[i]).pc < pc <==> i
            < n) by {
            assert(prev[i] == sites[i]);
        }
        lemma_pf_scalar_prefix(prev, pc, n);
        assert(sites.last() == sites[m]);
    }
}

proof fn lemma_pf_scalar_order(sites: Seq<PfScalarStoreSite>, i: int, j: int)
    requires
        0 <= i < j < sites.len(),
        forall|k: int| 0 < k < sites.len() ==> sites[k - 1].pc < (#[trigger] sites[k]).pc,
    ensures
        sites[i].pc < sites[j].pc,
    decreases j,
{
    if i + 1 < j {
        lemma_pf_scalar_order(sites, i, j - 1);
    }
}

pub(super) proof fn lemma_pf_scalar_count(sites: Seq<PfScalarStoreSite>, k: int)
    requires
        0 <= k < sites.len(),
        forall|i: int| 0 < i < sites.len() ==> sites[i - 1].pc < (#[trigger] sites[i]).pc,
    ensures
        pf_scalar_before(sites, sites[k].pc as nat) == k,
        pf_scalar_before(sites, sites[k].pc as nat + 1) == k + 1,
{
    assert forall|i: int| 0 <= i < sites.len() implies {
        let pc = (#[trigger] sites[i]).pc;
        &&& (pc < sites[k].pc <==> i < k)
        &&& (pc <= sites[k].pc <==> i <= k)
    } by {
        if i < k {
            lemma_pf_scalar_order(sites, i, k);
        }
        if k < i {
            lemma_pf_scalar_order(sites, k, i);
        }
    }
    lemma_pf_scalar_prefix(sites, sites[k].pc as nat, k);
    lemma_pf_scalar_prefix(sites, sites[k].pc as nat + 1, k + 1);
}

proof fn lemma_pf_tma_prefix(sites: Seq<PfTmaStoreSite>, pc: nat, k: int)
    requires
        0 <= k <= sites.len(),
        forall|i: int| 0 <= i < sites.len() ==> ((#[trigger] sites[i]).pc < pc <==> i < k),
    ensures
        pf_tma_stores_before(sites, pc) == k,
    decreases sites.len(),
{
    if sites.len() > 0 {
        let m = sites.len() - 1;
        let n = if k <= m {
            k
        } else {
            m
        };
        let prev = sites.drop_last();
        assert forall|i: int| 0 <= i < prev.len() implies ((#[trigger] prev[i]).pc < pc <==> i
            < n) by {
            assert(prev[i] == sites[i]);
        }
        lemma_pf_tma_prefix(prev, pc, n);
        assert(sites.last() == sites[m]);
    }
}

proof fn lemma_pf_tma_order(sites: Seq<PfTmaStoreSite>, i: int, j: int)
    requires
        0 <= i < j < sites.len(),
        forall|k: int| 0 < k < sites.len() ==> sites[k - 1].pc < (#[trigger] sites[k]).pc,
    ensures
        sites[i].pc < sites[j].pc,
    decreases j,
{
    if i + 1 < j {
        lemma_pf_tma_order(sites, i, j - 1);
    }
}

pub(super) proof fn lemma_pf_tma_count(sites: Seq<PfTmaStoreSite>, k: int)
    requires
        0 <= k < sites.len(),
        forall|i: int| 0 < i < sites.len() ==> sites[i - 1].pc < (#[trigger] sites[i]).pc,
    ensures
        pf_tma_stores_before(sites, sites[k].pc as nat) == k,
        pf_tma_stores_before(sites, sites[k].pc as nat + 1) == k + 1,
{
    assert forall|i: int| 0 <= i < sites.len() implies {
        let pc = (#[trigger] sites[i]).pc;
        &&& (pc < sites[k].pc <==> i < k)
        &&& (pc <= sites[k].pc <==> i <= k)
    } by {
        if i < k {
            lemma_pf_tma_order(sites, i, k);
        }
        if k < i {
            lemma_pf_tma_order(sites, k, i);
        }
    }
    lemma_pf_tma_prefix(sites, sites[k].pc as nat, k);
    lemma_pf_tma_prefix(sites, sites[k].pc as nat + 1, k + 1);
}

pub(super) proof fn lemma_pf_tma_all(sites: Seq<PfTmaStoreSite>, pc: nat)
    requires
        forall|i: int| 0 <= i < sites.len() ==> (#[trigger] sites[i]).pc < pc,
    ensures
        pf_tma_stores_before(sites, pc) == sites.len(),
{
    lemma_pf_tma_prefix(sites, pc, sites.len() as int);
}

pub(super) proof fn lemma_pf_tma_le(sites: Seq<PfTmaStoreSite>, pc: nat)
    ensures
        pf_tma_stores_before(sites, pc) <= sites.len(),
    decreases sites.len(),
{
    if sites.len() > 0 {
        lemma_pf_tma_le(sites.drop_last(), pc);
    }
}

} // verus!
