//! Read the frame tables and bind the manifest to the borrowed submissions.
use std::collections::BTreeSet;
use std::path::Path;

use verikernel_check::step_cert::{
    Axis, Binding, Bucket, Page, Reduction, Role, Slot, Stage, Step,
};
use verikernel_model::launch::TargetArch;
use verimath_model::opspec::Access;

use super::{Dimension, Direction, Error, Kind, Manifest, read};
use crate::{GraphManifestJson, target_arch_str};

pub(super) struct Frames {
    spec: Vec<u8>,
    program: Vec<u8>,
    launch: Vec<u8>,
}

impl Manifest {
    pub(super) fn load(&self, base: &Path) -> Result<Vec<Vec<Frames>>, Error> {
        let frame = |path: &Path| read(&GraphManifestJson::resolve_path(base, path));
        self.stages
            .iter()
            .map(|st| {
                st.buckets
                    .iter()
                    .map(|b| {
                        Ok(Frames {
                            spec: frame(&b.spec)?,
                            program: frame(&b.program)?,
                            launch: frame(&b.launch)?,
                        })
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) fn check_names(&self) -> Result<(), Error> {
        let mut seen = BTreeSet::new();
        for name in std::iter::once(&self.program)
            .chain(self.domains.iter().map(|d| &d.name))
            .chain(self.slots.iter().map(|s| &s.name))
            .chain(self.stages.iter().map(|s| &s.name))
        {
            if name.is_empty()
                || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                || !seen.insert(name)
            {
                return Err(Error::Input(format!(
                    "expected a unique identifier, got {name:?}"
                )));
            }
        }
        if self
            .repro_cmd
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
        {
            return Err(Error::Input("reproduction command is empty".into()));
        }
        let mut world = None;
        for st in &self.stages {
            if u16::try_from(st.bindings.len().saturating_add(self.domains.len())).is_err() {
                return Err(Error::Input(format!(
                    "{} exceeds the ABI parameter limit",
                    st.name
                )));
            }
            if let Some(split) = &st.reduction {
                if world.is_some_and(|n| n != split.world_size) {
                    return Err(Error::Input(format!(
                        "{} has a different group size",
                        st.name
                    )));
                }
                world = Some(split.world_size);
            }
        }
        Ok(())
    }

    pub(super) fn step<'a>(&self, frames: &'a [Vec<Frames>]) -> Result<Step<'a>, Error> {
        let target = [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ]
        .into_iter()
        .find(|&a| target_arch_str(a) == self.target_sm)
        .ok_or_else(|| Error::Input(format!("unsupported target {}", self.target_sm)))?;
        let slots = self
            .slots
            .iter()
            .map(|s| Slot {
                dtype: s.dtype.to_model(),
                role: match s.role {
                    Kind::Input => Role::Input,
                    Kind::Output => Role::Output,
                    Kind::Scratch => Role::Scratch,
                    Kind::Concat { left, right } => Role::Concat { left, right },
                    Kind::Paged { capacity } => Role::Paged { capacity },
                },
                shape: s
                    .shape
                    .iter()
                    .map(|d| match *d {
                        Dimension::Fixed(n) => Axis::Fixed(n),
                        Dimension::Rows { dim, width } => Axis::Rows { dim, width },
                    })
                    .collect(),
            })
            .collect();
        let stages = self
            .stages
            .iter()
            .zip(frames)
            .map(|(st, row)| Stage {
                axis: st.axis,
                bindings: st
                    .bindings
                    .iter()
                    .map(|a| Binding {
                        slot: a.slot,
                        page: a.page,
                        access: match a.access {
                            Direction::In => Access::In,
                            Direction::Out => Access::Out,
                            Direction::InOut => Access::InOut,
                        },
                    })
                    .collect(),
                buckets: st
                    .buckets
                    .iter()
                    .zip(row)
                    .map(|(guard, f)| Bucket {
                        min: guard.min,
                        max: guard.max,
                        spec: &f.spec,
                        program: &f.program,
                        launch: &f.launch,
                    })
                    .collect(),
                reduction: st.reduction.as_ref().map(|r| Reduction {
                    world_size: r.world_size,
                    width: r.width,
                    ends: r.ends.clone(),
                    local_error: r.local_error,
                    add_error: r.add_error,
                    total_error: r.total_error,
                    exponent: r.exponent,
                }),
            })
            .collect();
        Ok(Step {
            target,
            slots,
            stages,
            maxima: self.domains.iter().map(|d| d.max).collect(),
            writes: self
                .writes
                .iter()
                .map(|p| Page {
                    slot: p.slot,
                    index: p.index,
                })
                .collect(),
        })
    }
}
