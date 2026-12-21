//! Exercise the same external patch loader as the production recipe command.
use std::path::Path;
use veriengine::step::StepGraph;
use veriengine_testing::opt::{
    GraphPass, OpCandidate, OptRecipe, PatchSource, baseline_patch_for_op, compile_recipe,
};

pub fn load(base: &StepGraph, path: &Path) -> OpCandidate {
    let op = "residual_add";
    let recipe = OptRecipe {
        name: "residual".into(),
        description: "Use the certified residual launch".into(),
        passes: vec![GraphPass::ReplaceOp {
            op: op.into(),
            source: PatchSource::File {
                patch_path: path.to_str().unwrap().to_owned(),
            },
        }],
    };
    let compiled = compile_recipe(base, &recipe, None).expect("load candidate from disk");
    OpCandidate {
        op: op.into(),
        patch: baseline_patch_for_op(compiled.graph(), op).expect("compiled residual"),
    }
}
