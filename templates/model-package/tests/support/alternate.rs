//! Exercise an alternate implementation with the same packed layout and
//! launch ABI as the checked baseline.
use super::{ToyKernelArtifact, ToyKernelBundle, ToyModelConfig, build_toy_step_graph};
use veriengine_testing::opt::{LaunchAction, OpCandidate, PatchProvenance, baseline_patch_for_op};

pub fn build_alt_residual_candidate(
    cfg: &ToyModelConfig,
    alternate: &ToyKernelArtifact,
) -> OpCandidate {
    let kernels = ToyKernelBundle::certified(&alternate.target_sm).unwrap();
    let graph = build_toy_step_graph(cfg, &kernels).unwrap();
    let op = "residual_add";
    let mut patch = baseline_patch_for_op(&graph, op).unwrap();
    patch.provenance = PatchProvenance {
        target_sm: alternate.target_sm.clone(),
        repro_cmd: format!("kernels/build_kernels.sh {}", alternate.target_sm),
    };
    let LaunchAction::Kernel { module, entry, .. } = &mut patch.launches.last_mut().unwrap().action
    else {
        panic!("expected terminal residual sum")
    };
    assert_eq!(entry, "add_halves");
    *entry = "add_halves_reverse".to_owned();
    let decl = &mut patch.modules[module.index()];
    decl.name = "toy_alt_mod".to_owned();
    decl.sha256.clone_from(&alternate.sha256);
    decl.source.clone_from(&alternate.source);
    decl.kind = alternate.kind;
    OpCandidate {
        op: op.to_owned(),
        patch,
    }
}
