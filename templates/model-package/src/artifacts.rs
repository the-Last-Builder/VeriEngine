//! Immutable module identities emitted by the offline VeriKernel author.
//! Loading bytes and checking their digests remain engine responsibilities.
use veriengine::Diagnostic;
use veriengine::step::{
    DimExpr, KernelArg, KernelLaunchBuilder, ModuleId, ModuleKind, OpBuilder, ResourceSlice,
    StepBuilder,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToyKernelArtifact {
    pub sha256: String,
    pub source: String,
    pub kind: ModuleKind,
    pub target_sm: String,
}

impl ToyKernelArtifact {
    pub fn certified(target: &str, file: &str) -> Result<Self, Diagnostic> {
        let hashes = match target {
            "sm_120" => include_str!("../kernels/sm_120.sha256"),
            "sm_120a" => include_str!("../kernels/sm_120a.sha256"),
            "sm_90" => include_str!("../kernels/sm_90.sha256"),
            "sm_90a" => include_str!("../kernels/sm_90a.sha256"),
            _ => {
                return Err(Diagnostic::kernel_artifact(
                    "target_sm",
                    "sm_90, sm_90a, sm_120 or sm_120a",
                    target,
                    "no certified template artifacts for architecture",
                ));
            }
        };
        let digest = hashes
            .lines()
            .filter_map(|line| line.split_once("  "))
            .find_map(|(hash, name)| (name == file).then_some(hash))
            .ok_or_else(|| {
                Diagnostic::kernel_artifact(
                    file,
                    "registered kernel digest",
                    target,
                    "kernel is absent from the certified catalog",
                )
            })?;
        Ok(Self {
            sha256: digest.to_owned(),
            source: file.to_owned(),
            kind: if file.ends_with(".so") {
                ModuleKind::NvFatbin
            } else {
                ModuleKind::Cubin
            },
            target_sm: target.to_owned(),
        })
    }

    fn register(&self, b: &mut StepBuilder, name: &str, entry: &'static str) -> Kernel {
        let module = b.module(name, &self.sha256, &self.source, self.kind, &self.target_sm);
        Kernel { module, entry }
    }
}

/// Load-time head scaling and swappable runtime addition. Auxiliary
/// modules use the same architecture and immutable artifact root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToyKernelBundle {
    pub init: ToyKernelArtifact,
    pub step: ToyKernelArtifact,
}

impl ToyKernelBundle {
    pub fn certified(target: &str) -> Result<Self, Diagnostic> {
        Ok(Self {
            init: ToyKernelArtifact::certified(target, "toy_init_kernels.cubin")?,
            step: ToyKernelArtifact::certified(target, "toy_kernels.cubin")?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Kernel {
    module: ModuleId,
    entry: &'static str,
}

impl Kernel {
    pub fn launch<const N: usize>(
        self,
        op: &mut OpBuilder,
        grid: impl Into<DimExpr>,
        block: u32,
        args: [ResourceSlice; N],
    ) -> KernelLaunchBuilder<'_> {
        op.kernel_1d(
            self.module,
            self.entry,
            grid,
            block,
            args.into_iter().map(KernelArg::Slice).collect(),
        )
    }

    pub fn scalar(self, op: &mut OpBuilder, args: Vec<KernelArg>) {
        op.kernel_1d(self.module, self.entry, 1u64, 1, args);
    }
}

pub(crate) struct Kernels {
    pub origin: Kernel,
    pub advance: Kernel,
    pub positions: Kernel,
    pub head: Kernel,
    pub copy: Kernel,
    pub scalar_copy: Kernel,
    pub add: Kernel,
    pub persist: Kernel,
    pub unpack: Kernel,
    pub average: Kernel,
    pub multiply: Kernel,
    pub correction: Kernel,
    pub normalize: Kernel,
    pub seed: Kernel,
    pub zero: Kernel,
    pub one: Kernel,
    pub quarter: Kernel,
    pub scale_scores: Kernel,
    pub scale_gate: Kernel,
    pub exp_start: Kernel,
    pub horner: [Kernel; 8],
    pub square: Kernel,
    pub square_plus_one: Kernel,
}

impl Kernels {
    pub fn register(
        b: &mut StepBuilder,
        bundle: &ToyKernelBundle,
        scale: f32,
    ) -> Result<Self, Diagnostic> {
        let target = &bundle.init.target_sm;
        let reference = ToyKernelBundle::certified(target)?;
        let step = match bundle.step.kind {
            ModuleKind::NvFatbin => ToyKernelArtifact::certified(target, "libtoy_kernels.so")?,
            ModuleKind::Cubin => reference.step,
        };
        for (expected, actual) in [(&reference.init, &bundle.init), (&step, &bundle.step)] {
            if expected != actual {
                return Err(Diagnostic::kernel_artifact(
                    &actual.source,
                    format!("{expected:?}"),
                    format!("{actual:?}"),
                    "module identity does not match the checked catalog",
                ));
            }
        }
        let add = bundle.step.register(b, "toy_mod", "add_halves");
        let mut entry = |name: &'static str| -> Result<Kernel, Diagnostic> {
            let artifact = ToyKernelArtifact::certified(target, &format!("{name}.cubin"))?;
            Ok(artifact.register(b, name, name))
        };
        let copy = entry("copy_rows")?;
        let unit = entry("mul_add_one")?;
        Ok(Self {
            origin: entry("origin")?,
            advance: entry("advance")?,
            positions: entry("positions")?,
            add,
            copy,
            scalar_copy: entry("copy_one")?,
            persist: entry("persist")?,
            unpack: entry("unpack")?,
            average: entry("average")?,
            multiply: entry("multiply")?,
            correction: entry("correction")?,
            normalize: entry("normalize")?,
            seed: entry("inverse_seed")?,
            zero: entry("zero")?,
            one: entry("one")?,
            quarter: entry("quarter")?,
            scale_scores: entry("scale_scores")?,
            scale_gate: entry("scale_gate")?,
            exp_start: entry("exp_start")?,
            horner: [
                entry("exp_seventh")?,
                entry("exp_sixth")?,
                entry("exp_fifth")?,
                entry("exp_fourth")?,
                entry("exp_third")?,
                entry("exp_second")?,
                unit,
                unit,
            ],
            square: entry("square")?,
            square_plus_one: entry("square_plus_one")?,
            head: if scale == 1.0 {
                copy
            } else {
                bundle.init.register(b, "toy_init_mod", "half")
            },
        })
    }
}
