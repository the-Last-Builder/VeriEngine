//! Module, state, buffer, and weight-binding static verification passes.

use std::collections::BTreeSet;

use crate::ir::{
    BufferKind, Diagnostic, InputRole, ModuleDecl, StateDecl, StateKind, StateShardDecl, WeightBind,
};

use super::{
    MERGED_FRAME_ALIGN_BYTES, PAGE_PLANE_ALIGN_BYTES, VerifyCtx, is_valid_sha256_hex,
    is_valid_target_sm, target_sms_compatible,
};

impl VerifyCtx<'_> {
    pub(super) fn check_modules(&mut self) {
        let mut valid_sms: BTreeSet<&str> = BTreeSet::new();
        for (name, module) in &self.graph.modules {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "modules.<empty>",
                    "non-empty module name",
                    "empty string",
                    "module name must not be empty",
                ));
            }
            self.check_module_decl(&format!("modules.{name}"), module);
            if is_valid_target_sm(&module.target_sm) {
                valid_sms.insert(module.target_sm.as_str());
            }
        }
        if valid_sms.len() > 1 && !target_sms_compatible(valid_sms.iter().copied()) {
            self.errors.push(Diagnostic::verify(
                "modules.target_sm",
                "mutually compatible NVIDIA SM architectures runnable on a single GPU",
                format!("{valid_sms:?}"),
                "declared modules target incompatible NVIDIA SM architectures",
            ));
        }
    }

    fn check_module_decl(&mut self, subject: &str, module: &ModuleDecl) {
        if !is_valid_sha256_hex(&module.sha256) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.sha256"),
                "64 lowercase hex characters",
                &module.sha256,
                "module sha256 must be a 64-character lowercase hexadecimal digest",
            ));
        }
        if module.source.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.source"),
                "non-empty module source path",
                "empty string",
                "module source must not be empty",
            ));
        }
        if !is_valid_target_sm(&module.target_sm) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.target_sm"),
                "valid NVIDIA SM tag such as sm_86, sm_90a, or sm_120",
                &module.target_sm,
                "module target_sm must begin with `sm_` followed by architecture digits",
            ));
        }
    }

    pub(super) fn check_states(&mut self) {
        let mut expected_tpp: Option<(String, u32)> = None;
        let mut merged_cursor: u64 = 0;
        let mut has_paged = false;
        for (name, state) in &self.graph.states {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "states.<empty>",
                    "non-empty state name",
                    "empty string",
                    "state name must not be empty",
                ));
            }
            self.check_state_decl(name, state);
            if let StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } = state.kind
            {
                has_paged = true;
                if let Some((ref first_name, first_tpp)) = expected_tpp {
                    if tokens_per_page != first_tpp {
                        self.errors.push(Diagnostic::verify(
                            format!("states.{name}.tokens_per_page"),
                            format!("{first_tpp} (matching `{first_name}`)"),
                            tokens_per_page.to_string(),
                            "all Paged states in a StepGraph must share the same tokens_per_page",
                        ));
                    }
                } else if tokens_per_page > 0 {
                    expected_tpp = Some((name.clone(), tokens_per_page));
                }
                if let Some(page_bytes) = bytes_per_token.checked_mul(u64::from(tokens_per_page)) {
                    let aligned_plane = page_bytes
                        .checked_add(PAGE_PLANE_ALIGN_BYTES - 1)
                        .map(|v| (v / PAGE_PLANE_ALIGN_BYTES) * PAGE_PLANE_ALIGN_BYTES);
                    match aligned_plane.and_then(|sz| merged_cursor.checked_add(sz)) {
                        Some(next) => merged_cursor = next,
                        None => self.errors.push(Diagnostic::verify(
                            format!("states.{name}"),
                            "merged paged frame byte size fitting in u64",
                            "overflow",
                            "sum of 128-byte aligned Paged state planes overflows u64",
                        )),
                    }
                }
            }
        }
        if has_paged
            && merged_cursor
                .checked_add(MERGED_FRAME_ALIGN_BYTES - 1)
                .map(|v| (v / MERGED_FRAME_ALIGN_BYTES) * MERGED_FRAME_ALIGN_BYTES)
                .is_none()
        {
            self.errors.push(Diagnostic::verify(
                "states",
                "4096-byte aligned merged paged frame size fitting in u64",
                "overflow",
                "merged paged frame size overflows u64 when aligned to 4096 bytes",
            ));
        }
    }

    fn check_state_decl(&mut self, name: &str, state: &StateDecl) {
        let subject = format!("states.{name}");
        match state.kind {
            StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } => {
                if bytes_per_token == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_token"),
                        ">= 1",
                        "0",
                        "paged state bytes_per_token must be positive",
                    ));
                }
                if tokens_per_page == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.tokens_per_page"),
                        ">= 1",
                        "0",
                        "paged state tokens_per_page must be positive",
                    ));
                }
                if bytes_per_token
                    .checked_mul(u64::from(tokens_per_page))
                    .is_none()
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_page"),
                        "fits in u64",
                        "overflow",
                        "paged state bytes_per_token * tokens_per_page overflows u64",
                    ));
                }
            }
            StateKind::PerSeq { bytes_per_seq } => {
                if bytes_per_seq == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_seq"),
                        ">= 1",
                        "0",
                        "per-sequence state bytes_per_seq must be positive",
                    ));
                }
            }
            StateKind::Fixed { bytes } => {
                if bytes == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes"),
                        ">= 1",
                        "0",
                        "fixed state bytes must be positive",
                    ));
                }
            }
        }

        if let Some(ref shard) = state.shard {
            match shard {
                StateShardDecl::ByPosition { group } => {
                    if !self.graph.topology.groups.contains_key(group) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard"),
                            "declared topology group",
                            group,
                            "state ByPosition shard references undeclared topology group",
                        ));
                    } else {
                        self.used_topology_groups.insert(group.clone());
                    }
                }
                StateShardDecl::ByHeads { group, segments } => {
                    match self.graph.topology.groups.get(group) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.shard"),
                                "declared topology group",
                                group,
                                "state ByHeads shard references undeclared topology group",
                            ));
                        }
                        Some(&world_size) => {
                            self.used_topology_groups.insert(group.clone());
                            if world_size > 0
                                && (*segments == 0 || !segments.is_multiple_of(world_size))
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.shard.segments"),
                                    format!("positive multiple of group `{group}` size {world_size}"),
                                    segments.to_string(),
                                    "ByHeads segment count must be evenly divisible by topology group size",
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn check_buffers(&mut self) {
        for (name, decl) in &self.graph.buffers {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "buffers.<empty>",
                    "non-empty buffer name",
                    "empty string",
                    "buffer name must not be empty",
                ));
            }
            let subject = format!("buffers.{name}");
            if !decl.size_bytes.is_const() {
                self.buffer_has_vars.insert(name.clone());
            }
            if let Some(bound) = self.check_expr(&format!("{subject}.size_bytes"), &decl.size_bytes)
            {
                let min_elem_bytes = decl.dtype.bytes_for_elements(1).unwrap_or(1);
                if bound == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.size_bytes"),
                        ">= 1 byte",
                        "0",
                        "buffer maximum byte size must be at least 1",
                    ));
                } else if bound < min_elem_bytes {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.size_bytes"),
                        format!(">= {min_elem_bytes} bytes for {:?}", decl.dtype),
                        format!("{bound} bytes"),
                        "buffer maximum byte size is smaller than one element of its dtype",
                    ));
                }
                self.buffer_max_bytes.insert(name.clone(), bound);
            }

            match &decl.kind {
                BufferKind::Input { fill: Some(role) } => match role {
                    InputRole::PageTable { state } => match self.graph.states.get(state) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "declared paged state name",
                                state,
                                "buffer input role references undeclared state",
                            ));
                        }
                        Some(st) if !matches!(st.kind, StateKind::Paged { .. }) => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "StateKind::Paged",
                                format!("{:?}", st.kind),
                                "PageTable input role must reference a Paged state",
                            ));
                        }
                        Some(_) => {}
                    },
                    InputRole::SlotIds { state } => match self.graph.states.get(state) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "declared per-sequence state name",
                                state,
                                "buffer input role references undeclared state",
                            ));
                        }
                        Some(st) if !matches!(st.kind, StateKind::PerSeq { .. }) => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "StateKind::PerSeq",
                                format!("{:?}", st.kind),
                                "SlotIds input role must reference a PerSeq state",
                            ));
                        }
                        Some(_) => {}
                    },
                    _ => {}
                },
                BufferKind::Weight { bind } => {
                    let mut size_vars = BTreeSet::new();
                    decl.size_bytes.collect_vars(&mut size_vars);
                    if !size_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "constant load-time byte size",
                            format!("depends on vars {size_vars:?}"),
                            "Weight and Source buffer size_bytes must be constant",
                        ));
                    }
                    if let Some(wb) = bind {
                        self.check_weight_bind(&format!("{subject}.bind"), wb);
                    }
                }
                BufferKind::Source { bind } => {
                    let mut size_vars = BTreeSet::new();
                    decl.size_bytes.collect_vars(&mut size_vars);
                    if !size_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "constant load-time byte size",
                            format!("depends on vars {size_vars:?}"),
                            "Weight and Source buffer size_bytes must be constant",
                        ));
                    }
                    self.check_weight_bind(&format!("{subject}.bind"), bind);
                }
                BufferKind::Peer { group } => {
                    if decl.dtype != crate::ir::DType::U64 {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.dtype"),
                            "DType::U64",
                            format!("{:?}", decl.dtype),
                            "peer base-address table buffer must have dtype U64",
                        ));
                    }
                    let mut size_vars = BTreeSet::new();
                    decl.size_bytes.collect_vars(&mut size_vars);
                    if !size_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "constant 8 * group_size bytes",
                            format!("depends on vars {size_vars:?}"),
                            "peer base-address table buffer size must be constant",
                        ));
                    }
                    match self.graph.topology.groups.get(group) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.group"),
                                "declared topology group",
                                group,
                                "peer buffer references undeclared topology group",
                            ));
                        }
                        Some(&group_size) => {
                            self.used_topology_groups.insert(group.clone());
                            let expected_bytes = u64::from(group_size).saturating_mul(8);
                            if let Some(&actual_bytes) = self.buffer_max_bytes.get(name)
                                && actual_bytes != expected_bytes
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.size_bytes"),
                                    format!("{expected_bytes} bytes (8 * group `{group}` size {group_size})"),
                                    format!("{actual_bytes} bytes"),
                                    "peer base-address table buffer size must equal 8 * group_size",
                                ));
                            }
                        }
                    }
                }
                BufferKind::Input { fill: None }
                | BufferKind::Output { .. }
                | BufferKind::InOut
                | BufferKind::Workspace
                | BufferKind::Carry => {}
            }
        }
    }

    fn check_weight_bind(&mut self, subject: &str, bind: &WeightBind) {
        match bind {
            WeightBind::Tensor { source_name, shard } => {
                if source_name.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "non-empty checkpoint tensor name",
                        "empty string",
                        "weight tensor source_name must not be empty",
                    ));
                }
                if let Some(s) = shard {
                    if !self.graph.topology.groups.contains_key(&s.group) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard.group"),
                            "declared topology group",
                            &s.group,
                            "weight shard references undeclared topology group",
                        ));
                    } else {
                        self.used_topology_groups.insert(s.group.clone());
                    }
                }
            }
            WeightBind::Concat { sources, .. } => {
                if sources.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "at least 1 source in Concat",
                        "0 sources",
                        "Concat weight binding must list at least one source",
                    ));
                }
                for (i, src) in sources.iter().enumerate() {
                    self.check_weight_bind(&format!("{subject}.concat[{i}]"), src);
                }
            }
            WeightBind::Interleave {
                sources,
                group_size,
            } => {
                if sources.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "at least 1 source in Interleave",
                        "0 sources",
                        "Interleave weight binding must list at least one source",
                    ));
                }
                if *group_size == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.group_size"),
                        ">= 1",
                        "0",
                        "Interleave group_size must be positive",
                    ));
                }
                for (i, src) in sources.iter().enumerate() {
                    self.check_weight_bind(&format!("{subject}.interleave[{i}]"), src);
                }
            }
            WeightBind::ByGroup { group, per_rank } => {
                match self.graph.topology.groups.get(group) {
                    None => {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.group"),
                            "declared topology group",
                            group,
                            "ByGroup weight binding references undeclared topology group",
                        ));
                    }
                    Some(&expected_ranks) => {
                        self.used_topology_groups.insert(group.clone());
                        if per_rank.len() != expected_ranks as usize {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.per_rank"),
                                format!("{expected_ranks} bindings for group `{group}`"),
                                per_rank.len().to_string(),
                                "ByGroup per_rank length must match topology group size",
                            ));
                        }
                    }
                }
                for (i, src) in per_rank.iter().enumerate() {
                    self.check_weight_bind(&format!("{subject}.per_rank[{i}]"), src);
                }
            }
        }
    }
}
