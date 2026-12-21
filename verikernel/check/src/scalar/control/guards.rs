//! Index both nearest aligned sites in one reverse traversal. Branches
//! controlling both domains carry both bits; no second label search.
use super::*;
use crate::model_proofs::satisfaction::guards::*;
use satisfaction::guards::*;

verus! {

#[derive(Copy, Clone)]
pub(super) struct Bits {
    pub(super) block: bool,
    pub(super) group: bool,
}

pub(super) open spec fn indexed(bits: Seq<Bits>, lines: Seq<FlatPtxLine>) -> bool {
    &&& bits.len() == 0 || bits.len() == lines.len()
    &&& forall|pc: int|
        #![trigger controls(lines,pc,Scope::Block)]
        #![trigger controls(lines,pc,Scope::Warpgroup)]
        0 <= pc < lines.len() ==> {
            let i = lines.len() - 1 - pc;
            &&& controls(lines, pc, Scope::Block) == (bits.len() > 0 && bits[i].block)
            &&& controls(lines, pc, Scope::Warpgroup) == (bits.len() > 0 && bits[i].group)
        }
}

pub(super) fn empty(lines: &Vec<FlatPtxLine>) -> (out: (Vec<Bits>, bool))
    requires
        !(exists|j: int| 0 <= j < lines.len() && #[trigger] lines@[j] is BranchIf) || !(exists|
            j: int,
        |
            0 <= j < lines.len() && (aligned(#[trigger] lines@[j], Scope::Warpgroup) || aligned(
                lines@[j],
                Scope::Block,
            ))),
    ensures
        indexed(out.0@, lines@),
        out.1 == guarded_barrier(lines@),
{
    assert forall|pc: int, s: Scope| 0 <= pc < lines.len() implies !(#[trigger] controls(
        lines@,
        pc,
        s,
    )) by {
        if controls(lines@, pc, s) {
            let j = choose|j: int|
                pc < j < lines.len() && j < join(lines@, pc) && aligned(#[trigger] lines@[j], s);
            assert(lines@[pc] is BranchIf);
            assert(aligned(lines@[j], Scope::Warpgroup) || aligned(lines@[j], Scope::Block));
        }
    }
    (Vec::new(), false)
}

pub(super) open spec fn resolved(lines: Seq<FlatPtxLine>, positions: Seq<usize>) -> bool {
    forall|id: u32|
        1 <= id <= positions.len() ==> spec_find_label(lines, id) == Some(
            #[trigger] positions[id - 1] as nat,
        )
}

fn target(positions: &Vec<usize>, id: u32, len: usize) -> (out: Option<usize>)
    ensures
        out is Some ==> 1 <= id <= positions.len() && out->Some_0 == positions@[id - 1]
            && out->Some_0 < len,
{
    if id == 0 || id as usize > positions.len() {
        return None;
    }
    let t = positions[id as usize - 1];
    if t < len {
        Some(t)
    } else {
        None
    }
}

fn region_end(lines: &Vec<FlatPtxLine>, positions: &Vec<usize>, pc: usize) -> (out: Option<usize>)
    requires
        resolved(lines@, positions@),
        pc < lines.len(),
    ensures
        out is Some ==> out->Some_0 == join(lines@, pc as int) && out->Some_0 < lines.len(),
{
    let FlatPtxLine::BranchIf { target_label, .. } = &lines[pc] else {
        return Some(pc);
    };
    let t = target(positions, *target_label, lines.len())?;
    assert(spec_find_label(lines@, *target_label) == Some(t as nat));
    // Supported If and While tests jump forward. A backward conditional
    // cannot be treated as a reconverged test in a collective program.
    if t <= pc {
        return None;
    }
    if let FlatPtxLine::Branch { target_label } = &lines[t - 1] {
        let u = target(positions, *target_label, lines.len())?;
        assert(spec_find_label(lines@, *target_label) == Some(u as nat));
        if u > t {
            return Some(u);
        }
        if u >= pc {
            return None;
        }
    }
    Some(t)
}

pub(super) fn index(lines: &Vec<FlatPtxLine>, positions: &Vec<usize>) -> (out: Option<
    (Vec<Bits>, bool),
>)
    requires
        resolved(lines@, positions@),
    ensures
        out is Some ==> indexed(out->Some_0.0@, lines@) && out->Some_0.1 == guarded_barrier(lines@),
{
    let mut pc = lines.len();
    let mut group = pc;
    let mut block = pc;
    let mut watched = false;
    let mut bits = Vec::<Bits>::with_capacity(pc);
    while pc > 0
        invariant
            resolved(lines@, positions@),
            pc <= group <= lines.len(),
            pc <= block <= lines.len(),
            group < lines.len() ==> aligned(lines@[group as int], Scope::Warpgroup),
            block < lines.len() ==> aligned(lines@[block as int], Scope::Block),
            forall|j: int| pc <= j < group ==> !aligned(#[trigger] lines@[j], Scope::Warpgroup),
            forall|j: int| pc <= j < block ==> !aligned(#[trigger] lines@[j], Scope::Block),
            bits.len() == lines.len() - pc,
            watched == (exists|j: int|
                pc <= j < lines.len() && #[trigger] controls(lines@, j, Scope::Block)),
            forall|j: int|
                #![trigger controls(lines@,j,Scope::Block)]
                #![trigger controls(lines@,j,Scope::Warpgroup)]
                pc <= j < lines.len() ==> {
                    let i = lines.len() - 1 - j;
                    &&& controls(lines@, j, Scope::Block) == bits@[i].block
                    &&& controls(lines@, j, Scope::Warpgroup) == bits@[i].group
                },
        decreases pc,
    {
        pc -= 1;
        let end = region_end(lines, positions, pc)?;
        proof {
            lemma_nearest(lines@, pc as int, group as int, Scope::Warpgroup);
            lemma_nearest(lines@, pc as int, block as int, Scope::Block);
        }
        watched = watched || block < end;
        bits.push(Bits { block: block < end, group: group < end });
        if let FlatPtxLine::Inst { inst } = &lines[pc] {
            if matches!(inst,KernelInst::BarSync) {
                block = pc;
            } else if let Some(true) = classify(inst) {
                group = pc;
            }
        }
    }
    Some((bits, watched))
}

} // verus!
