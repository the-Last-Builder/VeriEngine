//! Static verification for modules, dynamic state pools, and typed buffers.

use std::collections::BTreeSet;

use crate::ir::{
    BufId, BufferDecl, BufferKind, DType, Diagnostic, DimExpr, ModuleDecl, StateDecl, StateKind,
    StateShardDecl,
};

use super::{
    MERGED_FRAME_ALIGN_BYTES, PAGE_PLANE_ALIGN_BYTES, VerifyCtx, is_valid_sha256_hex,
    is_valid_target_sm, target_sms_compatible,
};

impl<'a> VerifyCtx<'a> {
    pub(super) fn check_modules(&mut self) {
        let mut seen = BTreeSet::new();
        let mut valid_sms: Vec<&str> = Vec::new();

        for (idx, module) in self.graph.modules.iter().enumerate() {
            let subject = format!("modules.{}", module.name);
            if module.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("modules[{idx}].name"),
                    "non-empty module name",
                    "empty string",
                    "module name must not be empty",
                ));
            } else if !seen.insert(module.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    &subject,
                    "unique module name",
                    &module.name,
                    "duplicate module name in StepGraph",
                ));
            }
            self.check_module_decl(&subject, module);
            if is_valid_target_sm(&module.target_sm) {
                valid_sms.push(module.target_sm.as_str());
            }
        }

        if valid_sms.len() > 1 && !target_sms_compatible(valid_sms.iter().copied()) {
            self.errors.push(Diagnostic::verify(
                "modules.target_sm",
                "mutually compatible target_sm set",
                format!("{valid_sms:?}"),
                "StepGraph mixes incompatible module target_sm architectures",
            ));
        }
    }

    fn check_module_decl(&mut self, subject: &str, module: &ModuleDecl) {
        if !is_valid_sha256_hex(&module.sha256) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.sha256"),
                "64 lowercase hex characters",
                &module.sha256,
                "invalid module SHA-256 digest",
            ));
        }
        if module.source.trim().is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.source"),
                "non-empty artifact source path",
                "empty string",
                "module source must not be empty",
            ));
        }
        if !is_valid_target_sm(&module.target_sm) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.target_sm"),
                "valid NVIDIA target_sm tag (e.g., sm_86, sm_90a, sm_120)",
                &module.target_sm,
                "invalid module target_sm tag",
            ));
        }
    }

    pub(super) fn check_states(&mut self) {
        let mut seen = BTreeSet::new();
        let mut expected_tpp: Option<(String, u32)> = None;
        let mut merged_cursor: u64 = 0;
        let mut has_paged = false;

        for (idx, state) in self.graph.states.iter().enumerate() {
            if state.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("states[{idx}].name"),
                    "non-empty state name",
                    "empty string",
                    "state name must not be empty",
                ));
            } else if !seen.insert(state.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    format!("states.{}", state.name),
                    "unique state name",
                    &state.name,
                    "duplicate state name in StepGraph",
                ));
            }
            self.check_state_decl(state);

            if let StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } = state.kind
            {
                has_paged = true;
                if let Some((ref first_name, first_tpp)) = expected_tpp {
                    if tokens_per_page != first_tpp {
                        self.errors.push(Diagnostic::verify(
                            format!("states.{}.tokens_per_page", state.name),
                            format!("{first_tpp} (matching `{first_name}`)"),
                            tokens_per_page.to_string(),
                            "all Paged states in a StepGraph must share the same tokens_per_page",
                        ));
                    }
                } else if tokens_per_page > 0 {
                    expected_tpp = Some((state.name.clone(), tokens_per_page));
                }

                if let Some(page_bytes) = bytes_per_token.checked_mul(u64::from(tokens_per_page)) {
                    let aligned_plane = page_bytes
                        .checked_add(PAGE_PLANE_ALIGN_BYTES - 1)
                        .map(|v| (v / PAGE_PLANE_ALIGN_BYTES) * PAGE_PLANE_ALIGN_BYTES);
                    match aligned_plane.and_then(|sz| merged_cursor.checked_add(sz)) {
                        Some(next) => merged_cursor = next,
                        None => self.errors.push(Diagnostic::verify(
                            format!("states.{}", state.name),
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
                "4096-byte aligned merged frame size fitting in u64",
                "overflow",
                "merged paged frame alignment overflows u64",
            ));
        }
    }

    fn check_state_decl(&mut self, state: &StateDecl) {
        let subject = format!("states.{}", state.name);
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
                        "Paged state bytes_per_token must be positive",
                    ));
                }
                if tokens_per_page == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.tokens_per_page"),
                        ">= 1",
                        "0",
                        "Paged state tokens_per_page must be positive",
                    ));
                }
                if bytes_per_token > 0
                    && tokens_per_page > 0
                    && bytes_per_token
                        .checked_mul(u64::from(tokens_per_page))
                        .is_none()
                {
                    self.errors.push(Diagnostic::verify(
                        &subject,
                        "bytes_per_token * tokens_per_page fitting in u64",
                        "overflow",
                        "Paged state page byte size overflows u64",
                    ));
                }
            }
            StateKind::PerSeq { bytes_per_seq } => {
                if bytes_per_seq == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_seq"),
                        ">= 1",
                        "0",
                        "PerSeq state bytes_per_seq must be positive",
                    ));
                }
            }
        }

        if let Some(shard) = state.shard {
            match shard {
                StateShardDecl::ByPosition { group } => {
                    if group.index() >= self.graph.groups.len() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard.group"),
                            "declared topology group ID",
                            group.to_string(),
                            "state shard references undeclared topology group",
                        ));
                    }
                }
                StateShardDecl::ByHeads { group, segments } => {
                    if group.index() >= self.graph.groups.len() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard.group"),
                            "declared topology group ID",
                            group.to_string(),
                            "state shard references undeclared topology group",
                        ));
                    }
                    if segments == 0 {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard.segments"),
                            ">= 1",
                            "0",
                            "ByHeads state shard segments must be positive",
                        ));
                    }
                }
            }
        }
    }

    pub(super) fn check_buffers(&mut self) {
        let mut seen = BTreeSet::new();
        for (idx, buf) in self.graph.buffers.iter().enumerate() {
            let id = BufId(idx as u32);
            let subject = format!("buffers.{}", buf.name);
            if buf.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("buffers[{idx}].name"),
                    "non-empty buffer name",
                    "empty string",
                    "buffer name must not be empty",
                ));
            } else if !seen.insert(buf.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    &subject,
                    "unique buffer name",
                    &buf.name,
                    "duplicate buffer name in StepGraph",
                ));
            }
            self.check_buffer_decl(id, &subject, buf);
        }
    }

    fn check_buffer_decl(&mut self, id: BufId, subject: &str, buf: &BufferDecl) {
        if buf.shape.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.shape"),
                "at least 1 shape dimension",
                "empty shape []",
                "buffer shape must not be empty",
            ));
            return;
        }

        let mut all_const = true;
        let mut shape_ok = true;
        for (dim_idx, dim_expr) in buf.shape.iter().enumerate() {
            if dim_expr.contains_rank() {
                shape_ok = false;
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.shape[{dim_idx}]"),
                    "rank-invariant shape expression (no DimExpr::Rank)",
                    format!("{dim_expr:?}"),
                    "buffer shape must not depend on DimExpr::Rank so all SPMD ranks allocate identical shapes",
                ));
            }
            if !dim_expr.is_const() {
                all_const = false;
            }
            match self.check_graph_expr(&format!("{subject}.shape[{dim_idx}]"), dim_expr) {
                Some(0) => {
                    shape_ok = false;
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.shape[{dim_idx}]"),
                        "max >= 1",
                        "0",
                        "buffer shape dimension upper bound must be positive",
                    ));
                }
                Some(_) => {}
                None => {
                    shape_ok = false;
                }
            }
        }

        if shape_ok {
            let total_expr = DimExpr::product(&buf.shape);
            if let Some(max_elems) = self.check_graph_expr(&format!("{subject}.shape"), &total_expr)
            {
                match buf.dtype.bytes_for_elements(max_elems) {
                    Some(0) => {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            ">= 1 byte",
                            "0 bytes",
                            "buffer byte size must be positive",
                        ));
                    }
                    Some(max_bytes) => {
                        self.buffer_max_bytes.insert(id, max_bytes);
                    }
                    None => {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "byte size fitting in u64",
                            "overflow",
                            "buffer byte size overflows u64",
                        ));
                    }
                }
            }
        }

        match buf.kind {
            BufferKind::Weight { .. } | BufferKind::Staging | BufferKind::Carry => {
                if !all_const {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.shape"),
                        "static constant shape (no runtime vars)",
                        "dynamic shape",
                        "Weight, Staging, and Carry buffers must have static constant shapes",
                    ));
                }
                if buf.export && matches!(buf.kind, BufferKind::Weight { .. } | BufferKind::Staging)
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.export"),
                        "export = false on Weight and Staging buffers",
                        "export = true",
                        "Weight and Staging buffers cannot be exported as cross-GPU VMM buffers",
                    ));
                }
            }
            BufferKind::Peer { group, target } => {
                self.check_peer_buffer_decl(id, subject, buf, group, target, all_const);
            }
            BufferKind::Multicast { group, target } => {
                self.check_multicast_buffer_decl(id, subject, buf, group, target);
            }
            BufferKind::Io(_) | BufferKind::Workspace => {}
        }
    }

    fn check_view_target(
        &mut self,
        id: BufId,
        subject: &str,
        kind_label: &str,
        group: crate::ir::GroupId,
        target: BufId,
    ) -> Option<&'a BufferDecl> {
        if self.graph.group(group).is_none() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.kind.group"),
                "declared topology group ID",
                group.to_string(),
                format!("{kind_label} buffer references undeclared topology group"),
            ));
        }
        if target == id {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.kind.target"),
                "distinct exported target BufId",
                target.to_string(),
                format!("{kind_label} buffer cannot target itself"),
            ));
            return None;
        }
        let Some(target_buf) = self.graph.buf(target) else {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.kind.target"),
                format!("BufId in 0..{}", self.graph.buffers.len()),
                target.to_string(),
                format!("{kind_label} buffer references undeclared target BufId"),
            ));
            return None;
        };
        if !target_buf.export {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.kind.target"),
                format!("target buffer `{}` marked export = true", target_buf.name),
                "export = false",
                format!("{kind_label} target buffer must be exported via VMM"),
            ));
        }
        if matches!(
            target_buf.kind,
            BufferKind::Peer { .. }
                | BufferKind::Multicast { .. }
                | BufferKind::Weight { .. }
                | BufferKind::Staging
        ) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.kind.target"),
                "Io, Workspace, or Carry target buffer",
                format!("{:?}", target_buf.kind),
                format!(
                    "{kind_label} buffer cannot target Peer, Multicast, Weight, or Staging buffers"
                ),
            ));
        }
        Some(target_buf)
    }

    fn check_peer_buffer_decl(
        &mut self,
        id: BufId,
        subject: &str,
        buf: &BufferDecl,
        group: crate::ir::GroupId,
        target: BufId,
        all_const: bool,
    ) {
        let _ = self.check_view_target(id, subject, "Peer", group, target);
        if !all_const {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.shape"),
                "static constant shape",
                "dynamic shape",
                "Peer table buffer must have a static constant shape",
            ));
        }
        if buf.dtype != DType::U64 {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.dtype"),
                "DType::U64",
                format!("{:?}", buf.dtype),
                "Peer table buffer must use DType::U64",
            ));
        }
        if buf.export {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.export"),
                "false",
                "true",
                "Peer table buffer cannot itself be exported",
            ));
        }
        if let Some(g) = self.graph.group(group) {
            let expected_bytes = u64::from(g.size) * 8;
            if let Some(&actual) = self.buffer_max_bytes.get(&id)
                && actual != expected_bytes
            {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.size_bytes"),
                    format!(
                        "{expected_bytes} bytes (group `{}` size {})",
                        g.name, g.size
                    ),
                    format!("{actual} bytes"),
                    "Peer table buffer size must equal group_size * 8 bytes",
                ));
            }
        }
    }

    fn check_multicast_buffer_decl(
        &mut self,
        id: BufId,
        subject: &str,
        buf: &BufferDecl,
        group: crate::ir::GroupId,
        target: BufId,
    ) {
        if buf.export {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.export"),
                "false",
                "true",
                "Multicast VA alias buffer cannot itself be exported",
            ));
        }
        if let Some(target_buf) = self.check_view_target(id, subject, "Multicast", group, target) {
            if buf.dtype != target_buf.dtype {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dtype"),
                    format!(
                        "{:?} (matching target `{}`)",
                        target_buf.dtype, target_buf.name
                    ),
                    format!("{:?}", buf.dtype),
                    "Multicast buffer dtype must match its target buffer dtype",
                ));
            }
            if buf.shape != target_buf.shape {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.shape"),
                    format!("shape matching target `{}`", target_buf.name),
                    format!("{:?}", buf.shape),
                    "Multicast buffer shape must match its target buffer shape",
                ));
            }
        }
    }
}
