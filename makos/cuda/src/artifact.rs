//! Content-addressed `.cubin` / ELF `.nv_fatbin` loading, SHA-256 verification,
//! SM compatibility checking, and peer SASS safety scanning.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use makos_step::{
    Diagnostic, ModuleDecl, ModuleKind, sha256_hex, target_sm_compatible_with_device,
};

static SASS_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Standard NVIDIA fatbin header magic (`0xba55ed50` little-endian).
const NV_FATBIN_MAGIC: u32 = 0xba55_ed50;
const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const SHN_XINDEX: u16 = 0xffff;

/// Decodes a validated 64-character lowercase hex SHA-256 string into 32 raw bytes.
pub fn decode_sha256_hex(hex: &str, subject: &str) -> Result<[u8; 32], Diagnostic> {
    if hex.len() != 64 {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "64 lowercase hex characters",
            hex,
            "invalid module SHA-256 digest length",
        ));
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[idx * 2]).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                subject,
                "lowercase hex SHA-256 digest",
                hex,
                "invalid hex character in SHA-256 digest",
            )
        })?;
        let lo = hex_nibble(bytes[idx * 2 + 1]).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                subject,
                "lowercase hex SHA-256 digest",
                hex,
                "invalid hex character in SHA-256 digest",
            )
        })?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

/// Checks whether a module's declared `target_sm` is legal to load on the active GPU.
pub fn check_device_sm_compatibility(
    module_name: &str,
    target_sm: &str,
    device_major: u32,
    device_minor: u32,
) -> Result<(), Diagnostic> {
    if !target_sm_compatible_with_device(target_sm, device_major, device_minor) {
        return Err(Diagnostic::kernel_artifact(
            format!("modules.{module_name}.target_sm"),
            format!("target_sm compatible with active GPU sm_{device_major}{device_minor}"),
            target_sm,
            "module target_sm is incompatible with active GPU compute capability",
        ));
    }
    Ok(())
}

/// Resolves a module binary file on disk from `roots` (supporting direct path, relative
/// `decl.source`, or content-addressed `blobs/<sha256>`), verifies exact SHA-256 digest,
/// and returns the verified raw file bytes.
pub fn load_verified_artifact_bytes(
    module_name: &str,
    decl: &ModuleDecl,
    roots: &[PathBuf],
) -> Result<(PathBuf, Vec<u8>), Diagnostic> {
    let resolved = resolve_artifact_path(module_name, decl, roots)?;
    let bytes = fs::read(&resolved).map_err(|err| {
        Diagnostic::kernel_artifact(
            format!("modules.{module_name}"),
            format!("readable artifact at `{}`", resolved.display()),
            err.to_string(),
            "failed to read kernel module artifact from disk",
        )
    })?;
    verify_artifact_sha256(module_name, decl, &bytes)?;
    Ok((resolved, bytes))
}

/// Verifies that `bytes` matches `decl.sha256` exactly before passing data to the driver.
pub fn verify_artifact_sha256(
    module_name: &str,
    decl: &ModuleDecl,
    bytes: &[u8],
) -> Result<(), Diagnostic> {
    let actual = sha256_hex(bytes);
    if actual != decl.sha256 {
        return Err(Diagnostic::kernel_artifact(
            format!("modules.{module_name}.sha256"),
            &decl.sha256,
            actual,
            format!(
                "SHA-256 digest mismatch for kernel artifact `{}`",
                decl.source
            ),
        ));
    }
    Ok(())
}

fn resolve_artifact_path(
    module_name: &str,
    decl: &ModuleDecl,
    roots: &[PathBuf],
) -> Result<PathBuf, Diagnostic> {
    let mut tried = Vec::new();

    // 1. Always prefer content-addressed `blobs/<sha256>` across all configured roots before
    //    consulting mutable `decl.source` paths (relative or absolute).
    for root in roots {
        let blob = root.join("blobs").join(&decl.sha256);
        if blob.is_file() {
            return Ok(blob);
        }
        tried.push(blob.display().to_string());
    }

    let src_path = Path::new(&decl.source);
    if src_path.is_absolute() {
        if src_path.is_file() {
            return Ok(src_path.to_path_buf());
        }
        tried.push(src_path.display().to_string());
    } else {
        for root in roots {
            let direct = root.join(src_path);
            if direct.is_file() {
                return Ok(direct);
            }
            tried.push(direct.display().to_string());
        }
        if src_path.is_file() {
            return Ok(src_path.to_path_buf());
        }
        tried.push(decl.source.clone());
    }

    Err(Diagnostic::kernel_artifact(
        format!("modules.{module_name}"),
        format!(
            "existing file for `{}` (sha256 {})",
            decl.source, decl.sha256
        ),
        format!("missing (searched: {})", tried.join(", ")),
        "kernel module artifact file not found",
    ))
}

/// Extracts one or more raw loadable images for `cuModuleLoadData` from verified artifact bytes.
///
/// - For `ModuleKind::Cubin`: validates the ELF magic and returns the raw `.cubin` bytes.
/// - For `ModuleKind::NvFatbin`: parses ELF64 sections cleanly without loading host symbols,
///   extracts `.nv_fatbin` (or `__nv_relfatbin`), and splits concatenated `0xba55ed50` fatbin
///   containers so multi-translation-unit shared libraries load every embedded device image.
pub fn extract_device_images(
    module_name: &str,
    decl: &ModuleDecl,
    bytes: &[u8],
) -> Result<Vec<Vec<u8>>, Diagnostic> {
    match decl.kind {
        ModuleKind::Cubin => {
            if bytes.len() < 4 || &bytes[..4] != ELF_MAGIC {
                return Err(Diagnostic::kernel_artifact(
                    format!("modules.{module_name}"),
                    "valid ELF .cubin binary starting with 0x7fELF",
                    format!("{} bytes without ELF header", bytes.len()),
                    "invalid raw .cubin artifact",
                ));
            }
            Ok(vec![bytes.to_vec()])
        }
        ModuleKind::NvFatbin => extract_nv_fatbin_images(module_name, &decl.source, bytes),
    }
}

/// Parses an ELF64 little-endian object (such as a `.so` shared library) and returns all
/// standalone fatbin container slices found inside `.nv_fatbin` / `__nv_relfatbin`.
pub fn extract_nv_fatbin_images(
    module_name: &str,
    source: &str,
    elf: &[u8],
) -> Result<Vec<Vec<u8>>, Diagnostic> {
    let subject = format!("modules.{module_name}({source})");
    if elf.len() < 64 || &elf[..4] != ELF_MAGIC {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "64-bit little-endian ELF shared object",
            format!("{} bytes without ELF header", elf.len()),
            "invalid ELF header while extracting .nv_fatbin",
        ));
    }
    if elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "ELFCLASS64 (2) + ELFDATA2LSB (1)",
            format!("class={}, data={}", elf[4], elf[5]),
            "unsupported ELF class or endianness while extracting .nv_fatbin",
        ));
    }

    let e_shoff = usize::try_from(read_u64_le(elf, 40, &subject)?).map_err(|_| {
        Diagnostic::kernel_artifact(
            &subject,
            "e_shoff fitting in usize",
            "overflow",
            "ELF section header offset overflows usize",
        )
    })?;
    let e_shentsize = read_u16_le(elf, 58, &subject)? as usize;
    let raw_shnum = read_u16_le(elf, 60, &subject)?;
    let raw_shstrndx = read_u16_le(elf, 62, &subject)?;

    if e_shoff == 0 || e_shentsize < 64 {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "non-zero ELF64 section header table with entry size >= 64",
            format!("e_shoff={e_shoff}, e_shentsize={e_shentsize}"),
            "ELF binary lacks a valid section header table",
        ));
    }

    let shnum = if raw_shnum == 0 {
        let off = checked_add_off(e_shoff, 32, &subject, "e_shoff + 32 overflow")?;
        usize::try_from(read_u64_le(elf, off, &subject)?).map_err(|_| {
            Diagnostic::kernel_artifact(
                &subject,
                "shnum fitting in usize",
                "overflow",
                "ELF shnum overflow",
            )
        })?
    } else {
        usize::from(raw_shnum)
    };
    let shstrndx = if raw_shstrndx == SHN_XINDEX {
        let off = checked_add_off(e_shoff, 44, &subject, "e_shoff + 44 overflow")?;
        read_u32_le(elf, off, &subject)? as usize
    } else {
        usize::from(raw_shstrndx)
    };

    if shnum == 0 || shstrndx >= shnum {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "valid ELF section count and .shstrtab index",
            format!("shnum={shnum}, shstrndx={shstrndx}"),
            "invalid ELF section header index",
        ));
    }

    let shstr_off = e_shoff
        .checked_add(shstrndx.checked_mul(e_shentsize).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                &subject,
                "valid offset",
                "overflow",
                "shstrtab offset overflow",
            )
        })?)
        .ok_or_else(|| {
            Diagnostic::kernel_artifact(
                &subject,
                "valid offset",
                "overflow",
                "shstrtab offset overflow",
            )
        })?;
    let strtab_file_off = usize::try_from(read_u64_le(
        elf,
        checked_add_off(shstr_off, 24, &subject, "shstr_off + 24 overflow")?,
        &subject,
    )?)
    .map_err(|_| {
        Diagnostic::kernel_artifact(
            &subject,
            "strtab offset fitting in usize",
            "overflow",
            "strtab file offset overflow",
        )
    })?;
    let strtab_size = usize::try_from(read_u64_le(
        elf,
        checked_add_off(shstr_off, 32, &subject, "shstr_off + 32 overflow")?,
        &subject,
    )?)
    .map_err(|_| {
        Diagnostic::kernel_artifact(
            &subject,
            "strtab size fitting in usize",
            "overflow",
            "strtab size overflow",
        )
    })?;
    let strtab_end = strtab_file_off.checked_add(strtab_size).ok_or_else(|| {
        Diagnostic::kernel_artifact(
            &subject,
            "in-bounds .shstrtab",
            "overflow",
            "strtab overflow",
        )
    })?;
    let strtab = elf.get(strtab_file_off..strtab_end).ok_or_else(|| {
        Diagnostic::kernel_artifact(
            &subject,
            format!("file size >= {strtab_end}"),
            format!("{} bytes", elf.len()),
            "ELF .shstrtab section exceeds file size",
        )
    })?;

    let mut fatbin_sections: Vec<&[u8]> = Vec::new();
    for idx in 0..shnum {
        let sh_off = e_shoff
            .checked_add(idx.checked_mul(e_shentsize).ok_or_else(|| {
                Diagnostic::kernel_artifact(
                    &subject,
                    "valid section offset",
                    "overflow",
                    "section offset overflow",
                )
            })?)
            .ok_or_else(|| {
                Diagnostic::kernel_artifact(
                    &subject,
                    "valid section offset",
                    "overflow",
                    "section offset overflow",
                )
            })?;
        let name_idx = read_u32_le(elf, sh_off, &subject)? as usize;
        let sec_name = read_cstr(strtab, name_idx).unwrap_or("");
        if sec_name == ".nv_fatbin" || sec_name == "__nv_relfatbin" {
            let sec_off = usize::try_from(read_u64_le(
                elf,
                checked_add_off(sh_off, 24, &subject, "sh_off + 24 overflow")?,
                &subject,
            )?)
            .map_err(|_| {
                Diagnostic::kernel_artifact(
                    &subject,
                    "section offset fitting in usize",
                    "overflow",
                    "fatbin section offset overflow",
                )
            })?;
            let sec_size = usize::try_from(read_u64_le(
                elf,
                checked_add_off(sh_off, 32, &subject, "sh_off + 32 overflow")?,
                &subject,
            )?)
            .map_err(|_| {
                Diagnostic::kernel_artifact(
                    &subject,
                    "section size fitting in usize",
                    "overflow",
                    "fatbin section size overflow",
                )
            })?;
            let sec_end = sec_off.checked_add(sec_size).ok_or_else(|| {
                Diagnostic::kernel_artifact(
                    &subject,
                    "in-bounds fatbin section",
                    "overflow",
                    "section size overflow",
                )
            })?;
            let sec_bytes = elf.get(sec_off..sec_end).ok_or_else(|| {
                Diagnostic::kernel_artifact(
                    &subject,
                    format!("file size >= {sec_end}"),
                    format!("{} bytes", elf.len()),
                    "ELF .nv_fatbin section exceeds file size",
                )
            })?;
            if !sec_bytes.is_empty() {
                fatbin_sections.push(sec_bytes);
            }
        }
    }

    if fatbin_sections.is_empty() {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "ELF section `.nv_fatbin` or `__nv_relfatbin`",
            "none found",
            "shared object contains no embedded CUDA fatbin section",
        ));
    }

    let mut images = Vec::new();
    for sec in fatbin_sections {
        split_fatbin_containers(&subject, sec, &mut images)?;
    }

    if images.is_empty() {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "at least one valid 0xba55ed50 fatbin container",
            "0 containers",
            "no valid NVIDIA fatbin containers found in .nv_fatbin section",
        ));
    }
    Ok(images)
}

fn split_fatbin_containers(
    subject: &str,
    section: &[u8],
    out: &mut Vec<Vec<u8>>,
) -> Result<(), Diagnostic> {
    let mut cursor = 0usize;
    while cursor + 16 <= section.len() {
        let magic = read_u32_le(section, cursor, subject)?;
        if magic == 0 {
            // Skip zero padding inserted between linked translation-unit fatbins.
            cursor += 8;
            continue;
        }
        if magic != NV_FATBIN_MAGIC {
            return Err(Diagnostic::kernel_artifact(
                subject,
                format!("NVIDIA fatbin magic {NV_FATBIN_MAGIC:#010x}"),
                format!("{magic:#010x} at section offset {cursor}"),
                "corrupted or unrecognized fatbin container header inside .nv_fatbin",
            ));
        }
        let header_size = usize::from(read_u16_le(
            section,
            checked_add_off(cursor, 6, subject, "fatbin cursor + 6 overflow")?,
            subject,
        )?);
        let payload_size_u64 = read_u64_le(
            section,
            checked_add_off(cursor, 8, subject, "fatbin cursor + 8 overflow")?,
            subject,
        )?;
        let payload_size = usize::try_from(payload_size_u64).map_err(|_| {
            Diagnostic::kernel_artifact(
                subject,
                "fatbin payload_size fitting in usize",
                payload_size_u64.to_string(),
                "fatbin payload_size exceeds usize",
            )
        })?;
        if header_size < 16 {
            return Err(Diagnostic::kernel_artifact(
                subject,
                "fatbin header_size >= 16",
                header_size.to_string(),
                "invalid fatbin header_size",
            ));
        }
        let total = header_size.checked_add(payload_size).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                subject,
                "valid fatbin size",
                "overflow",
                "fatbin size overflow",
            )
        })?;
        let end = cursor.checked_add(total).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                subject,
                "in-bounds fatbin",
                "overflow",
                "fatbin end overflow",
            )
        })?;
        let slice = section.get(cursor..end).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                subject,
                format!("fatbin end <= section len {}", section.len()),
                end.to_string(),
                "truncated fatbin container inside .nv_fatbin section",
            )
        })?;
        out.push(slice.to_vec());
        // Fatbin records are 8-byte aligned when linked across object files.
        cursor = end.checked_next_multiple_of(8).ok_or_else(|| {
            Diagnostic::kernel_artifact(
                subject,
                "8-byte aligned fatbin cursor",
                "overflow",
                "fatbin cursor alignment overflow",
            )
        })?;
    }
    Ok(())
}

/// Scans compiled device binary SASS via `cuobjdump -sass` when a kernel takes a `Peer`
/// address table, blocking multicast TMA global instructions that can hang NVLink Fabric.
pub fn scan_peer_sass_forbidden(
    module_name: &str,
    entry: &str,
    image_bytes: &[u8],
) -> Result<(), Diagnostic> {
    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let pid = std::process::id();
    let seq = SASS_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let hash_prefix = &sha256_hex(image_bytes)[..16];
    let tmp_path = std::env::temp_dir().join(format!("makos-sass-{pid}-{seq}-{hash_prefix}.bin"));
    fs::write(&tmp_path, image_bytes).map_err(|err| {
        Diagnostic::kernel_artifact(
            format!("modules.{module_name}::{entry}"),
            "writable temporary file for SASS scan",
            err.to_string(),
            "failed to write temporary artifact for peer SASS verification",
        )
    })?;
    let _tmp_guard = TempFileGuard(tmp_path.clone());

    let output = Command::new("cuobjdump")
        .arg("-sass")
        .arg(&tmp_path)
        .output();
    drop(_tmp_guard);

    let output = output.map_err(|err| {
        Diagnostic::kernel_artifact(
            format!("modules.{module_name}::{entry}"),
            "available `cuobjdump` tool for peer kernel SASS verification",
            err.to_string(),
            "failed to execute `cuobjdump -sass` for peer-accessing kernel",
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Diagnostic::kernel_artifact(
            format!("modules.{module_name}::{entry}"),
            "cuobjdump exit status 0",
            format!("status {:?}: {}", output.status.code(), stderr.trim()),
            "cuobjdump -sass failed while auditing peer-accessing kernel",
        ));
    }

    let sass = String::from_utf8_lossy(&output.stdout);
    check_sass_text_for_peer_multicast(module_name, entry, &sass)
}

/// Pure-CPU fail-closed check inspecting disassembled SASS text for forbidden peer multicast
/// TMA / bulk copy / multimem instructions (`*.MULTICAST`, `LDGMC`, `STGMC`, `REDGMC`, `ATOMGMC`,
/// `MULTIMEM`).
///
/// - When `cuobjdump -sass` `Function : <name>` headers are present, `entry` MUST be present and
///   contain at least one decoded SASS instruction; inspection is scoped to `entry` (plus all
///   sibling functions in the image if `entry` emits any non-inlined `CALL`/`CAL` instruction so
///   device helpers cannot hide forbidden multicast ops).
/// - When `Function :` headers are absent, the text MUST still contain at least one decoded SASS
///   instruction (rejecting PTX-only fatbins where `cuobjdump -sass` prints only metadata/empty text).
pub fn check_sass_text_for_peer_multicast(
    module_name: &str,
    entry: &str,
    sass: &str,
) -> Result<(), Diagnostic> {
    let subject = format!("modules.{module_name}::{entry}");
    if sass.trim().is_empty() {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "non-empty disassembled SASS for peer-accessing kernel",
            "empty cuobjdump -sass output",
            "peer SASS verification failed closed: no disassembled SASS instructions present (PTX-only artifact?)",
        ));
    }

    let mut sections: Vec<(&str, Vec<(&str, String)>)> = Vec::new();
    let mut headerless_insts: Vec<(&str, String)> = Vec::new();
    let mut current_fn: Option<&str> = None;

    for line in sass.lines() {
        if let Some(fn_name) = parse_cuobjdump_function(line) {
            current_fn = Some(fn_name);
            sections.push((fn_name, Vec::new()));
            continue;
        }
        if let Some(opcode) = extract_sass_opcode(line) {
            if let Some((_, insts)) = sections.last_mut() {
                if current_fn.is_some() {
                    insts.push((line.trim(), opcode));
                }
            } else {
                headerless_insts.push((line.trim(), opcode));
            }
        }
    }

    if sections.is_empty() {
        if headerless_insts.is_empty() {
            return Err(Diagnostic::kernel_artifact(
                subject,
                "at least one decoded SASS instruction",
                "0 SASS instructions (metadata / PTX-only output)",
                "peer SASS verification failed closed: cuobjdump produced no SASS instructions",
            ));
        }
        for (raw_line, opcode) in &headerless_insts {
            if is_forbidden_peer_opcode(opcode) {
                return Err(Diagnostic::kernel_artifact(
                    subject,
                    "no peer multicast TMA/bulk or multimem (LDGMC/STGMC/REDGMC/ATOMGMC) SASS instructions",
                    (*raw_line).to_owned(),
                    "peer-accessing kernel contains forbidden multicast/multimem SASS instruction",
                ));
            }
        }
        return Ok(());
    }

    let mut found_target = false;
    let mut target_inst_count = 0usize;
    let mut target_has_device_call = false;

    for (fn_name, insts) in &sections {
        if *fn_name != entry {
            continue;
        }
        found_target = true;
        target_inst_count += insts.len();
        for (raw_line, opcode) in insts {
            if is_forbidden_peer_opcode(opcode) {
                return Err(Diagnostic::kernel_artifact(
                    subject,
                    "no peer multicast TMA/bulk or multimem (LDGMC/STGMC/REDGMC/ATOMGMC) SASS instructions",
                    (*raw_line).to_owned(),
                    "peer-accessing kernel contains forbidden multicast/multimem SASS instruction",
                ));
            }
            if is_device_call_opcode(opcode) {
                target_has_device_call = true;
            }
        }
    }

    if !found_target {
        return Err(Diagnostic::kernel_artifact(
            subject,
            format!("`Function : {entry}` section in cuobjdump -sass output"),
            "entry function missing from SASS disassembly",
            "peer SASS verification failed closed: target kernel entry not found in SASS output",
        ));
    }
    if target_inst_count == 0 {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "at least one decoded SASS instruction inside target kernel",
            "0 SASS instructions",
            "peer SASS verification failed closed: target kernel has no decoded SASS instructions",
        ));
    }

    // If `entry` emits a non-inlined device call (`CALL`/`CAL`), conservatively audit all sibling
    // functions in the same device image so device helpers cannot conceal forbidden multicast ops.
    if target_has_device_call {
        for (fn_name, insts) in &sections {
            if *fn_name == entry {
                continue;
            }
            for (raw_line, opcode) in insts {
                if is_forbidden_peer_opcode(opcode) {
                    return Err(Diagnostic::kernel_artifact(
                        format!("{subject} -> {fn_name}"),
                        "no forbidden multicast/multimem SASS in callees reachable from peer kernel",
                        (*raw_line).to_owned(),
                        "peer-accessing kernel emits non-inlined CALL and device image contains forbidden multicast/multimem SASS",
                    ));
                }
            }
        }
    }

    Ok(())
}

fn parse_cuobjdump_function(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("Function :")?;
    let name = rest.split_whitespace().next()?;
    if name.is_empty() { None } else { Some(name) }
}

/// Extracts the uppercase SASS instruction opcode from a `cuobjdump -sass` line (for example,
/// `/*0020*/ @P0 LDGMC.E.ADD.32.STRONG.SYS R5, [RZ.U32+UR4] ; /* 0x... */` -> `"LDGMC.E.ADD.32.STRONG.SYS"`).
fn extract_sass_opcode(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if !trimmed.starts_with("/*") {
        return None;
    }
    let close_idx = trimmed.find("*/")?;
    let pc_hex = trimmed[2..close_idx].trim();
    if pc_hex.is_empty() || !pc_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let after_pc = trimmed[close_idx + 2..].trim();
    if after_pc.is_empty() || after_pc.starts_with("/*") {
        return None;
    }
    let mut tokens = after_pc.split_whitespace();
    let mut tok = tokens.next()?;
    if tok.starts_with('@') {
        tok = tokens.next()?;
    }
    let op = tok.trim_end_matches(';');
    if op.is_empty() || !op.bytes().next()?.is_ascii_alphabetic() {
        return None;
    }
    Some(op.to_ascii_uppercase())
}

fn matches_mnemonic_prefix(opcode_upper: &str, prefix: &str) -> bool {
    opcode_upper
        .strip_prefix(prefix)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

fn is_forbidden_peer_opcode(opcode_upper: &str) -> bool {
    opcode_upper.contains("MULTICAST")
        || opcode_upper.contains("MULTIMEM")
        || matches_mnemonic_prefix(opcode_upper, "LDGMC")
        || matches_mnemonic_prefix(opcode_upper, "STGMC")
        || matches_mnemonic_prefix(opcode_upper, "REDGMC")
        || matches_mnemonic_prefix(opcode_upper, "ATOMGMC")
}

fn is_device_call_opcode(opcode_upper: &str) -> bool {
    matches_mnemonic_prefix(opcode_upper, "CALL") || matches_mnemonic_prefix(opcode_upper, "CAL")
}

/// Verified sibling `<cubin_path>.vkcert.json` provenance certificate emitted by `verikernel compile`.
#[derive(serde::Deserialize)]
struct VkCertFile {
    format_version: u32,
    cubin_sha256: String,
    entry: String,
    target_sm: String,
    solver: String,
    multicast_verified: bool,
}

/// Enforces that any kernel launched by an op accessing `BufferKind::Multicast` carries a valid,
/// untampered dual-SMT `verikernel` provenance certificate `<cubin_path>.vkcert.json`.
pub fn verify_verikernel_multicast_cert(
    module_name: &str,
    decl: &ModuleDecl,
    resolved_path: &Path,
    entry: &str,
) -> Result<(), Diagnostic> {
    let subject = format!("modules.{module_name}::{entry}");
    if decl.kind != ModuleKind::Cubin {
        return Err(Diagnostic::kernel_artifact(
            subject,
            "ModuleKind::Cubin with sibling .vkcert.json certificate",
            format!("{:?}", decl.kind),
            "BufferKind::Multicast kernels require a dual-SMT verikernel-compiled .cubin + .vkcert.json",
        ));
    }
    let cert_path = PathBuf::from(format!("{}.vkcert.json", resolved_path.display()));
    let raw = fs::read_to_string(&cert_path).map_err(|err| {
        Diagnostic::kernel_artifact(
            &subject,
            format!("readable verikernel certificate `{}`", cert_path.display()),
            err.to_string(),
            "BufferKind::Multicast kernel is missing required sibling .vkcert.json provenance certificate",
        )
    })?;
    let cert: VkCertFile = serde_json::from_str(&raw).map_err(|err| {
        Diagnostic::kernel_artifact(
            &subject,
            "valid JSON verikernel .vkcert.json certificate",
            err.to_string(),
            "failed to parse sibling .vkcert.json provenance certificate",
        )
    })?;
    if cert.format_version != 1 {
        return Err(Diagnostic::kernel_artifact(
            &subject,
            "vkcert format_version == 1",
            cert.format_version.to_string(),
            "unsupported .vkcert.json certificate version",
        ));
    }
    if cert.cubin_sha256 != decl.sha256 {
        return Err(Diagnostic::kernel_artifact(
            &subject,
            format!("vkcert cubin_sha256 == {}", decl.sha256),
            cert.cubin_sha256,
            "sibling .vkcert.json cubin_sha256 does not match loaded module SHA-256",
        ));
    }
    if cert.entry != entry {
        return Err(Diagnostic::kernel_artifact(
            &subject,
            format!("vkcert entry == `{entry}`"),
            cert.entry,
            "sibling .vkcert.json entry symbol does not match launched kernel entry",
        ));
    }
    if cert.target_sm != decl.target_sm {
        return Err(Diagnostic::kernel_artifact(
            &subject,
            format!("vkcert target_sm == `{}`", decl.target_sm),
            cert.target_sm,
            "sibling .vkcert.json target_sm does not match declared module target_sm",
        ));
    }
    if cert.solver != "dual" {
        return Err(Diagnostic::kernel_artifact(
            &subject,
            "vkcert solver == \"dual\"",
            cert.solver,
            "BufferKind::Multicast kernel certificate must be dual-SMT (Z3 and CVC5) verified",
        ));
    }
    if !cert.multicast_verified {
        return Err(Diagnostic::kernel_artifact(
            &subject,
            "vkcert multicast_verified == true",
            "false",
            "sibling .vkcert.json was not verified with multi-GPU multicast proof obligations",
        ));
    }
    Ok(())
}

fn checked_add_off(
    base: usize,
    delta: usize,
    subject: &str,
    msg: &str,
) -> Result<usize, Diagnostic> {
    base.checked_add(delta)
        .ok_or_else(|| Diagnostic::kernel_artifact(subject, "in-bounds offset", "overflow", msg))
}

fn read_u16_le(bytes: &[u8], off: usize, subject: &str) -> Result<u16, Diagnostic> {
    let end = checked_add_off(off, 2, subject, "u16 offset overflow")?;
    let slice = bytes.get(off..end).ok_or_else(|| {
        Diagnostic::kernel_artifact(
            subject,
            format!("at least {end} bytes"),
            format!("{} bytes", bytes.len()),
            "unexpected EOF reading u16 from ELF/fatbin",
        )
    })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize, subject: &str) -> Result<u32, Diagnostic> {
    let end = checked_add_off(off, 4, subject, "u32 offset overflow")?;
    let slice = bytes.get(off..end).ok_or_else(|| {
        Diagnostic::kernel_artifact(
            subject,
            format!("at least {end} bytes"),
            format!("{} bytes", bytes.len()),
            "unexpected EOF reading u32 from ELF/fatbin",
        )
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize, subject: &str) -> Result<u64, Diagnostic> {
    let end = checked_add_off(off, 8, subject, "u64 offset overflow")?;
    let slice = bytes.get(off..end).ok_or_else(|| {
        Diagnostic::kernel_artifact(
            subject,
            format!("at least {end} bytes"),
            format!("{} bytes", bytes.len()),
            "unexpected EOF reading u64 from ELF/fatbin",
        )
    })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(table: &[u8], start: usize) -> Option<&str> {
    let tail = table.get(start..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&tail[..nul]).ok()
}

#[cfg(test)]
mod tests {
    use makos_step::ErrorCategory;

    use super::*;

    fn make_fatbin_container(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&NV_FATBIN_MAGIC.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // version
        out.extend_from_slice(&16u16.to_le_bytes()); // header_size
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn build_synthetic_elf_with_fatbin(section_name: &str, section_data: &[u8]) -> Vec<u8> {
        // Layout:
        //   [0..64): ELF64 header
        //   [64..64+shstr_len): .shstrtab
        //   [fat_off..fat_off+section_data.len()): fatbin section
        //   [sh_off..): 3 section headers (NULL, .shstrtab, section_name)
        let mut shstrtab = Vec::new();
        shstrtab.push(0);
        let shstr_name_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");
        let fat_name_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(section_name.as_bytes());
        shstrtab.push(0);

        let shstr_file_off = 64usize;
        let fat_file_off = (shstr_file_off + shstrtab.len()).next_multiple_of(8);
        let sh_off = (fat_file_off + section_data.len()).next_multiple_of(8);

        let mut elf = vec![0u8; sh_off + 3 * 64];
        elf[0..4].copy_from_slice(ELF_MAGIC);
        elf[4] = ELFCLASS64;
        elf[5] = ELFDATA2LSB;
        elf[6] = 1; // EV_CURRENT
        elf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
        elf[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx = 1

        elf[shstr_file_off..shstr_file_off + shstrtab.len()].copy_from_slice(&shstrtab);
        elf[fat_file_off..fat_file_off + section_data.len()].copy_from_slice(section_data);

        // Section header 1: .shstrtab
        let sh1 = sh_off + 64;
        elf[sh1..sh1 + 4].copy_from_slice(&shstr_name_off.to_le_bytes());
        elf[sh1 + 24..sh1 + 32].copy_from_slice(&(shstr_file_off as u64).to_le_bytes());
        elf[sh1 + 32..sh1 + 40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes());

        // Section header 2: fatbin section
        let sh2 = sh_off + 128;
        elf[sh2..sh2 + 4].copy_from_slice(&fat_name_off.to_le_bytes());
        elf[sh2 + 24..sh2 + 32].copy_from_slice(&(fat_file_off as u64).to_le_bytes());
        elf[sh2 + 32..sh2 + 40].copy_from_slice(&(section_data.len() as u64).to_le_bytes());

        elf
    }

    #[test]
    fn elf64_nv_fatbin_extracts_single_and_multi_tu_containers() {
        let c1 = make_fatbin_container(b"payload_one_1234");
        let c2 = make_fatbin_container(b"payload_two_56789012");
        let mut combined = Vec::new();
        combined.extend_from_slice(&c1);
        combined.extend_from_slice(&[0u8; 8]); // alignment zero pad
        combined.extend_from_slice(&c2);

        let elf = build_synthetic_elf_with_fatbin(".nv_fatbin", &combined);
        let images = extract_nv_fatbin_images("test_mod", "libtest.so", &elf).unwrap();
        assert_eq!(images.len(), 2);
        assert_eq!(images[0], c1);
        assert_eq!(images[1], c2);

        // Missing .nv_fatbin section is cleanly rejected as KernelArtifact.
        let no_fat = build_synthetic_elf_with_fatbin(".text", &[1, 2, 3, 4]);
        let err = extract_nv_fatbin_images("test_mod", "libno.so", &no_fat).unwrap_err();
        assert_eq!(err.category, ErrorCategory::KernelArtifact);
    }

    #[test]
    fn sha256_mismatch_sm_incompat_and_peer_sass_are_rejected_as_kernel_artifact() {
        let data = b"\x7fELFsample-cubin-bytes";
        let good_sha = sha256_hex(data);
        let mut bad_sha = good_sha.clone();
        bad_sha.replace_range(0..1, if good_sha.starts_with('0') { "1" } else { "0" });

        let decl_bad = ModuleDecl {
            name: "m0".to_owned(),
            sha256: bad_sha,
            source: "sample.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_120".to_owned(),
        };
        let err = verify_artifact_sha256("m0", &decl_bad, data).unwrap_err();
        assert_eq!(err.category, ErrorCategory::KernelArtifact);
        assert!(err.to_string().contains(&good_sha));

        // sm_100a must be rejected on sm_120.
        let sm_err = check_device_sm_compatibility("m0", "sm_100a", 12, 0).unwrap_err();
        assert_eq!(sm_err.category, ErrorCategory::KernelArtifact);
        assert!(check_device_sm_compatibility("m0", "sm_120", 12, 0).is_ok());

        // Peer multicast TMA SASS rejected, normal SASS accepted.
        assert!(
            check_sass_text_for_peer_multicast("m0", "k0", "/*0010*/ LDG.E R0, [R2.64] ;").is_ok()
        );
        let sass_err = check_sass_text_for_peer_multicast(
            "m0",
            "k0",
            "/*0020*/ UTMACCTL.MULTICAST.2D [R4], [R6] ;",
        )
        .unwrap_err();
        assert_eq!(sass_err.category, ErrorCategory::KernelArtifact);

        // Function-scoped SASS scan: a non-peer sibling kernel using multicast TMA must NOT
        // falsely reject `peer_k`, whereas multicast/MULTIMEM inside `peer_k` IS rejected.
        let multi_fn_sass = "\
        \tcode for sm_120\n\
        \t\tFunction : non_peer_tma_kernel\n\
        \t/*0010*/ UTMALDG.2D.MULTICAST [R4], [R6] ;\n\
        \t\tFunction : peer_k\n\
        \t/*0010*/ LDG.E R0, [R2.64] ;\n";
        assert!(check_sass_text_for_peer_multicast("m0", "peer_k", multi_fn_sass).is_ok());
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "non_peer_tma_kernel", multi_fn_sass)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        // Real sm_90a / sm_100a / sm_120a SASS emitted by nvcc for multimem.ld_reduce (`LDGMC`)
        // and cp.async.bulk multicast (`UBLKCP.S.G.MULTICAST`) must be rejected.
        let ldgmc_sass = "\
        \t\tFunction : peer_k\n\
        \t/*0020*/ LDGMC.E.ADD.32.STRONG.SYS R5, [RZ.U32+UR4] ;\n";
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "peer_k", ldgmc_sass)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        let ublkcp_sass = "\
        \t\tFunction : peer_k\n\
        \t/*00b0*/ @P0 UBLKCP.S.G.MULTICAST [UR6], [UR8], UR4 ;\n";
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "peer_k", ublkcp_sass)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        let multimem_sass = "\
        \t\tFunction : peer_k\n\
        \t/*0010*/ MULTIMEM.LD_REDUCE.SYS.ADD.F32 R0, [R2] ;\n";
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "peer_k", multimem_sass)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        // Fail-closed: PTX-only output (no SASS instructions), empty output, or missing entry
        // function header must be rejected rather than silently passing.
        let ptx_only_output = "Fatbin ptx code:\n================\narch = sm_120\n";
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "peer_k", ptx_only_output)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "peer_k", "")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "missing_entry", multi_fn_sass)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        // Non-inlined device CALL inside peer_k conservatively catches forbidden helper SASS.
        let call_helper_sass = "\
        \t\tFunction : helper_fn\n\
        \t/*0010*/ LDGMC.E.ADD.32.STRONG.SYS R5, [RZ.U32+UR4] ;\n\
        \t\tFunction : peer_k\n\
        \t/*0010*/ CALL.REL.NOINC `helper_fn` ;\n\
        \t/*0020*/ EXIT ;\n";
        assert_eq!(
            check_sass_text_for_peer_multicast("m0", "peer_k", call_helper_sass)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
    }

    #[test]
    fn blobs_sha256_precedes_stale_source_and_malformed_elf_offsets_never_panic() {
        let dir = std::env::temp_dir().join(format!("makos-art-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("blobs")).unwrap();

        let good_bytes = b"\x7fELFgood-cubin-bytes";
        let good_sha = sha256_hex(good_bytes);
        fs::write(dir.join("stale.cubin"), b"\x7fELFstale-bytes").unwrap();
        fs::write(dir.join("blobs").join(&good_sha), good_bytes).unwrap();

        let decl = ModuleDecl {
            name: "m0".to_owned(),
            sha256: good_sha.clone(),
            source: "stale.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_120".to_owned(),
        };
        let (path, loaded) = load_verified_artifact_bytes("m0", &decl, std::slice::from_ref(&dir))
            .expect("content-addressed blobs/<sha256> must win over stale source path");
        assert!(path.ends_with(&decl.sha256));
        assert_eq!(loaded, good_bytes);

        // Absolute stale `decl.source` must still yield to `blobs/<sha256>`, and a second
        // root's `blobs/<sha256>` must win over a first root's stale relative source file.
        let abs_decl = ModuleDecl {
            name: "m0".to_owned(),
            sha256: good_sha.clone(),
            source: dir.join("stale.cubin").display().to_string(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_120".to_owned(),
        };
        let (abs_path, abs_loaded) =
            load_verified_artifact_bytes("m0", &abs_decl, std::slice::from_ref(&dir))
                .expect("blobs/<sha256> must win over stale absolute source path");
        assert!(abs_path.ends_with(&good_sha));
        assert_eq!(abs_loaded, good_bytes);

        let dir_stale =
            std::env::temp_dir().join(format!("makos-art-stale-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir_stale);
        fs::create_dir_all(&dir_stale).unwrap();
        fs::write(dir_stale.join("stale.cubin"), b"\x7fELFstale-first-root").unwrap();
        let (multi_path, multi_loaded) =
            load_verified_artifact_bytes("m0", &decl, &[dir_stale.clone(), dir.clone()])
                .expect("second root blobs/<sha256> must win over first root stale relative file");
        assert!(multi_path.ends_with(&good_sha));
        assert_eq!(multi_loaded, good_bytes);
        let _ = fs::remove_dir_all(&dir_stale);
        let _ = fs::remove_dir_all(&dir);

        // Extreme ELF64 e_shoff near u64::MAX must return KernelArtifact without overflow panic.
        let mut bad_elf = vec![0u8; 64];
        bad_elf[0..4].copy_from_slice(ELF_MAGIC);
        bad_elf[4] = ELFCLASS64;
        bad_elf[5] = ELFDATA2LSB;
        bad_elf[40..48].copy_from_slice(&(u64::MAX - 8).to_le_bytes()); // e_shoff
        bad_elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        bad_elf[60..62].copy_from_slice(&0u16.to_le_bytes()); // triggers extended shnum read at e_shoff + 32
        bad_elf[62..64].copy_from_slice(&1u16.to_le_bytes());
        let err = extract_nv_fatbin_images("m0", "bad.so", &bad_elf).unwrap_err();
        assert_eq!(err.category, ErrorCategory::KernelArtifact);
    }

    #[test]
    fn verify_verikernel_multicast_cert_enforces_exact_provenance() {
        let dir = std::env::temp_dir().join(format!("makos-vkcert-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cubin_path = dir.join("nvls.cubin");
        let cubin_bytes = b"\x7fELFmock-nvls";
        fs::write(&cubin_path, cubin_bytes).unwrap();
        let sha = sha256_hex(cubin_bytes);
        let decl = ModuleDecl {
            name: "m_nvls".to_owned(),
            sha256: sha.clone(),
            source: "nvls.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_90a".to_owned(),
        };

        // Missing sibling .vkcert.json rejected with KernelArtifact.
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        let cert_path = PathBuf::from(format!("{}.vkcert.json", cubin_path.display()));
        let write_cert = |sha_v: &str, entry: &str, sm: &str, solver: &str, mc: bool| {
            let body = serde_json::json!({
                "format_version": 1u32,
                "cubin_sha256": sha_v,
                "entry": entry,
                "target_sm": sm,
                "solver": solver,
                "multicast_verified": mc,
            });
            fs::write(&cert_path, serde_json::to_string_pretty(&body).unwrap()).unwrap();
        };

        // Valid dual-SMT multicast cert passes.
        write_cert(&sha, "k_nvls", "sm_90a", "dual", true);
        verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls").unwrap();

        // Any tampered field fails closed with KernelArtifact.
        write_cert(&"0".repeat(64), "k_nvls", "sm_90a", "dual", true);
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        write_cert(&sha, "other_entry", "sm_90a", "dual", true);
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        write_cert(&sha, "k_nvls", "sm_120a", "dual", true);
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        write_cert(&sha, "k_nvls", "sm_90a", "z3", true);
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        write_cert(&sha, "k_nvls", "sm_90a", "dual", false);
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        let mut fatbin_decl = decl;
        fatbin_decl.kind = ModuleKind::NvFatbin;
        write_cert(&sha, "k_nvls", "sm_90a", "dual", true);
        assert_eq!(
            verify_verikernel_multicast_cert("m_nvls", &fatbin_decl, &cubin_path, "k_nvls")
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
