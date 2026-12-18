//! In reverse order a single nearest collective answers every region query,
//! including nested branches. No per-line storage unless both kinds occur.
use super::*;
use satisfaction::guards::*;

verus! {

pub(super) open spec fn indexed(bits: Seq<bool>, lines: Seq<FlatPtxLine>) -> bool {
    &&& bits.len() == 0 || bits.len() == lines.len()
    &&& forall|pc: int|
        0 <= pc < lines.len() ==> #[trigger] controls(lines, pc) == (bits.len() > 0
            && bits[lines.len() - 1 - pc])
}

pub(super) fn empty(lines: &Vec<FlatPtxLine>) -> (bits: Vec<bool>)
    requires
        !(exists|j: int| 0 <= j < lines.len() && #[trigger] lines@[j] is BranchIf) || !(exists|
            j: int,
        |
            0 <= j < lines.len() && aligned(#[trigger] lines@[j])),
    ensures
        indexed(bits@, lines@),
{
    assert forall|pc: int| 0 <= pc < lines.len() implies !(#[trigger] controls(lines@, pc)) by {
        if controls(lines@, pc) {
            assert(lines@[pc] is BranchIf);
        }
    }
    Vec::new()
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

pub(super) fn index(lines: &Vec<FlatPtxLine>, positions: &Vec<usize>) -> (out: Option<Vec<bool>>)
    requires
        resolved(lines@, positions@),
    ensures
        out is Some ==> indexed(out->Some_0@, lines@),
{
    let mut pc = lines.len();
    let mut nearest = pc;
    let mut bits = Vec::with_capacity(pc);
    while pc > 0
        invariant
            resolved(lines@, positions@),
            pc <= nearest <= lines.len(),
            nearest < lines.len() ==> aligned(lines@[nearest as int]),
            forall|j: int| pc <= j < nearest ==> !aligned(#[trigger] lines@[j]),
            bits.len() == lines.len() - pc,
            forall|j: int|
                pc <= j < lines.len() ==> #[trigger] controls(lines@, j) == bits@[lines.len() - 1
                    - j],
        decreases pc,
    {
        pc -= 1;
        let end = region_end(lines, positions, pc)?;
        proof {
            lemma_nearest(lines@, pc as int, nearest as int);
        }
        bits.push(nearest < end);
        if let FlatPtxLine::Inst { inst } = &lines[pc] {
            if let Some(true) = classify(inst) {
                nearest = pc;
            }
        }
    }
    Some(bits)
}

} // verus!
