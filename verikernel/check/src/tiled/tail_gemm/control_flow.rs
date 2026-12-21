//! A controlling branch for any extra collective also controls the preceding SS issue.
use super::sites::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general::*, guards};
use vstd::prelude::*;

verus! {

impl Change {
    pub proof fn label(self, id: u32, n: nat)
        requires
            self.valid(),
        ensures
            spec_find_label_from(self.a.lines, id, n) == spec_find_label_from(self.b.lines, id, n),
            match spec_find_label_from(self.a.lines, id, n) {
                Some(pc) => pc < self.a.lines.len() && self.a.at(pc) is Label && !self.a.inside(pc),
                _ => true,
            },
        decreases self.a.lines.len() - n,
    {
        if n < self.a.lines.len() {
            self.a.classify(n);
            self.b.classify(n);
            if !(self.a.at(n) is Label && self.a.at(n)->Label_id == id) {
                self.label(id, n + 1);
            }
        }
    }

    pub proof fn target(self, i: int)
        requires
            self.valid(),
            0 <= i < self.a.lines.len(),
            self.a.lines[i] is BranchIf,
        ensures
            guards::join(self.a.lines, i) == guards::join(self.b.lines, i),
    {
        let a = self.a;
        let b = self.b;
        a.classify(i as nat);
        assert(a.at(i as nat) == b.at(i as nat));
        let id = a.lines[i]->BranchIf_target_label;
        self.label(id, 0);
        if let Some(t) = spec_find_label(a.lines, id) {
            if t > i {
                a.classify((t - 1) as nat);
                b.classify((t - 1) as nat);
                if !a.extra((t - 1) as nat) {
                    assert(a.at((t - 1) as nat) == b.at((t - 1) as nat));
                    if let FlatPtxLine::Branch { target_label } = a.lines[t - 1] {
                        self.label(target_label, 0);
                    }
                }
            }
        }
    }

    proof fn controls(self, i: int, scope: CollectiveScope)
        requires
            self.valid(),
            branch_controls_scope(self.a.lines, i, scope),
        ensures
            branch_controls_scope(self.b.lines, i, scope),
    {
        let a = self.a;
        let b = self.b;
        self.target(i);
        let k = choose|k: int|
            i < k < a.lines.len() && k < guards::join(a.lines, i) && line_in_scope(
                #[trigger] a.lines[k],
                scope,
            );
        a.classify(i as nat);
        assert(a.at(i as nat) == b.at(i as nat));
        if a.extra(k as nat) {
            a.classify(k as nat);
            assert(a.site(k as nat));
            assert(scope is Warpgroup);
            let j = a.entry();
            assert(j < k);
            if i >= j {
                a.classify(i as nat);
                assert(false);
            }
            b.classify(j);
            assert(line_in_scope(b.lines[j as int], scope));
        } else {
            assert(a.at(k as nat) == b.at(k as nat));
            assert(line_in_scope(b.lines[k], scope));
        }
    }

    pub proof fn history(self, i: int, scope: CollectiveScope)
        requires
            self.valid(),
        ensures
            branch_controls_scope(self.a.lines, i, scope) == branch_controls_scope(
                self.b.lines,
                i,
                scope,
            ),
    {
        self.reverse();
        if branch_controls_scope(self.a.lines, i, scope) {
            self.controls(i, scope);
        }
        if branch_controls_scope(self.b.lines, i, scope) {
            self.flip().controls(i, scope);
        }
    }

    pub proof fn step(self, ctx: ThreadContext, t: ThreadState, n: nat)
        requires
            self.valid(),
            !self.a.extra(t.pc),
        ensures
            spec_step(self.a.lines, ctx, t) == spec_step(self.b.lines, ctx, t),
            spec_step_mem_event(self.a.lines, ctx, t, n) == spec_step_mem_event(
                self.b.lines,
                ctx,
                t,
                n,
            ),
            match spec_step(self.a.lines, ctx, t) {
                StepOutcome::Next(u) => t.pc < self.a.lines.len() && (u.pc == t.pc + 1
                    || !self.a.inside(u.pc)),
                _ => true,
            },
    {
        if t.pc < self.a.lines.len() {
            assert(self.a.at(t.pc) == self.b.at(t.pc));
            match self.a.at(t.pc) {
                FlatPtxLine::BranchIf { target_label, .. }
                | FlatPtxLine::Branch { target_label } => self.label(target_label, 0),
                _ => {},
            }
        }
    }
}

} // verus!
