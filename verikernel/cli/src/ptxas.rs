//! Fail-closed `ptxas` compilation and strict per-function resource/zero-spill parsing.

use serde::Serialize;
use std::fs;
use std::path::Path;
use std::process::Command;
use veriengine_step::sha256_hex;

/// Verified `.cubin` compilation metadata produced by `ptxas -O3 -arch=<arch> -v --warn-on-spills`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CubinBuildInfo {
    pub entry: String,
    pub arch: String,
    pub registers: u32,
    pub smem_bytes: u32,
    pub spill_bytes: u32,
    pub cubin_bytes: usize,
    pub sha256: String,
}

/// Compiles `ptx_path` into `staged_cubin` with `ptxas -O3 -arch=<arch> -v --warn-on-spills`,
/// strictly enforcing zero stack frame and zero register spills across EVERY function in the
/// compiled module. Removes `staged_cubin` on any failure.
pub fn compile_ptx_to_cubin(
    ptx_path: &Path,
    staged_cubin: &Path,
    expected_entry: &str,
    arch: &str,
) -> Result<CubinBuildInfo, String> {
    if !matches!(arch, "sm_90" | "sm_90a" | "sm_120" | "sm_120a") {
        return Err(format!(
            "unsupported target arch `{arch}` (expected `sm_90`, `sm_90a`, `sm_120`, or `sm_120a`)"
        ));
    }
    if let Some(parent) = staged_cubin.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create output directory `{}`: {e}",
                parent.display()
            )
        })?;
    }

    let output = Command::new("ptxas")
        .args(["-O3", &format!("-arch={arch}"), "-v", "--warn-on-spills"])
        .arg(ptx_path)
        .arg("-o")
        .arg(staged_cubin)
        .output()
        .map_err(|e| format!("failed to spawn `ptxas`: {e}"))?;

    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        let _ = fs::remove_file(staged_cubin);
        return Err(format!(
            "ptxas failed (status {}): {}",
            output.status,
            stderr.trim()
        ));
    }

    let (registers, smem_bytes, spill_bytes) = match parse_ptxas_verbose(&stderr, expected_entry) {
        Ok(stats) => stats,
        Err(err) => {
            let _ = fs::remove_file(staged_cubin);
            return Err(err);
        }
    };

    let cubin_data = fs::read(staged_cubin).map_err(|e| {
        let _ = fs::remove_file(staged_cubin);
        format!(
            "failed to read compiled cubin `{}`: {e}",
            staged_cubin.display()
        )
    })?;
    let digest = sha256_hex(&cubin_data);

    Ok(CubinBuildInfo {
        entry: expected_entry.to_owned(),
        arch: arch.to_owned(),
        registers,
        smem_bytes,
        spill_bytes,
        cubin_bytes: cubin_data.len(),
        sha256: digest,
    })
}

/// Strictly parses `ptxas -v` stderr across all entries and device helper `.func` blocks:
/// - Rejects non-zero stack/spill bytes in ANY entry or helper function.
/// - Requires `expected_entry` to be present with both a stack/spill line and `Used N registers`.
/// - Parses `N bytes smem` and `A+B bytes smem` conservatively via `checked_add`.
pub(crate) fn parse_ptxas_verbose(
    stderr: &str,
    expected_entry: &str,
) -> Result<(u32, u32, u32), String> {
    let header_needle = format!("Compiling entry function '{expected_entry}'");
    let mut current_fn: Option<String> = None;
    let mut in_target = false;
    let mut found_entry = false;
    let mut target_spill_bytes: Option<u32> = None;
    let mut target_registers: Option<u32> = None;
    let mut target_smem_bytes: u32 = 0;

    for raw_line in stderr.lines() {
        let line = raw_line.trim();
        if let Some(entry_name) = parse_compiling_entry_header(line) {
            current_fn = Some(entry_name.to_owned());
            in_target = line.contains(&header_needle);
            if in_target {
                found_entry = true;
            }
            continue;
        }
        if let Some(helper_name) = parse_function_properties_header(line) {
            // `Function properties for <name>` introduces either a helper `.func` block or
            // properties for the current function; only stay in_target if it names expected_entry.
            let is_target_props = helper_name == expected_entry;
            current_fn = Some(helper_name.to_owned());
            in_target = is_target_props;
            continue;
        }

        if line.contains("bytes stack frame") && line.contains("bytes spill stores") {
            let nums = extract_numbers_before(
                line,
                &[
                    "bytes stack frame",
                    "bytes spill stores",
                    "bytes spill loads",
                ],
            )?;
            let total_spill = nums[0]
                .checked_add(nums[1])
                .and_then(|v| v.checked_add(nums[2]))
                .ok_or_else(|| format!("stack/spill byte overflow in `{line}`"))?;
            if total_spill != 0 {
                let fn_label = current_fn.as_deref().unwrap_or("<unknown>");
                return Err(format!(
                    "function `{fn_label}` reported non-zero stack/spill bytes ({total_spill}): {line}"
                ));
            }
            if in_target {
                target_spill_bytes = Some(total_spill);
            }
        }

        if in_target && line.contains("Used ") && line.contains(" registers") {
            let regs = extract_number_between(line, "Used ", " registers")?;
            if regs == 0 {
                return Err(format!(
                    "ptxas reported 0 registers for entry `{expected_entry}`"
                ));
            }
            target_registers = Some(regs);
            if line.contains(" bytes smem") {
                target_smem_bytes = parse_smem_expr_before(line, " bytes smem")?;
            }
        }
    }

    if !found_entry {
        return Err(format!(
            "ptxas -v output missing expected entry `{expected_entry}`:\n{stderr}"
        ));
    }
    let regs = target_registers.ok_or_else(|| {
        format!("ptxas -v output missing register usage for `{expected_entry}`:\n{stderr}")
    })?;
    let spills = target_spill_bytes.ok_or_else(|| {
        format!("ptxas -v output missing stack/spill line for `{expected_entry}`:\n{stderr}")
    })?;
    Ok((regs, target_smem_bytes, spills))
}

fn parse_compiling_entry_header(line: &str) -> Option<&str> {
    let prefix = "Compiling entry function '";
    let start = line.find(prefix)? + prefix.len();
    let rest = &line[start..];
    let end = rest.find('\'')?;
    Some(&rest[..end])
}

fn parse_function_properties_header(line: &str) -> Option<&str> {
    let prefix = "Function properties for ";
    let start = line.find(prefix)? + prefix.len();
    let name = line[start..].trim();
    if name.is_empty() { None } else { Some(name) }
}

fn extract_numbers_before(line: &str, markers: &[&str]) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(markers.len());
    for marker in markers {
        out.push(extract_number_before(line, marker)?);
    }
    Ok(out)
}

fn extract_number_before(line: &str, marker: &str) -> Result<u32, String> {
    let pos = line
        .find(marker)
        .ok_or_else(|| format!("missing `{marker}` in ptxas line `{line}`"))?;
    let prefix = line[..pos].trim_end();
    let num_tok = prefix
        .rsplit(|c: char| !c.is_ascii_digit())
        .next()
        .unwrap_or("");
    num_tok
        .parse::<u32>()
        .map_err(|_| format!("failed to parse integer before `{marker}` in `{line}`"))
}

/// Parses either `<N> bytes smem` or `<A>+<B> bytes smem`, rejecting malformed `+` expressions.
fn parse_smem_expr_before(line: &str, marker: &str) -> Result<u32, String> {
    let pos = line
        .find(marker)
        .ok_or_else(|| format!("missing `{marker}` in ptxas line `{line}`"))?;
    let prefix = line[..pos].trim_end();
    let expr_tok = prefix
        .rsplit(|c: char| !c.is_ascii_digit() && c != '+')
        .next()
        .unwrap_or("");
    if expr_tok.is_empty() {
        return Err(format!("missing smem byte expression in `{line}`"));
    }
    let mut total: u32 = 0;
    for part in expr_tok.split('+') {
        if part.is_empty() {
            return Err(format!(
                "malformed smem expression `{expr_tok}` in `{line}`"
            ));
        }
        let v = part
            .parse::<u32>()
            .map_err(|_| format!("invalid smem integer `{part}` in `{line}`"))?;
        total = total
            .checked_add(v)
            .ok_or_else(|| format!("smem byte sum overflow in `{line}`"))?;
    }
    Ok(total)
}

fn extract_number_between(line: &str, start: &str, end: &str) -> Result<u32, String> {
    let s = line
        .find(start)
        .ok_or_else(|| format!("missing `{start}` in ptxas line `{line}`"))?
        + start.len();
    let rest = &line[s..];
    let e = rest
        .find(end)
        .ok_or_else(|| format!("missing `{end}` in ptxas line `{line}`"))?;
    rest[..e]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("failed to parse integer between `{start}` and `{end}` in `{line}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_and_plus_format_smem_and_helper_blocks() {
        let standard = "\
ptxas info    : 0 bytes gmem\n\
ptxas info    : Compiling entry function 'tiled_gemm_bf16' for 'sm_120a'\n\
ptxas info    : Function properties for tiled_gemm_bf16\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
ptxas info    : Used 24 registers, used 1 barriers, 8192 bytes smem\n";
        assert_eq!(
            parse_ptxas_verbose(standard, "tiled_gemm_bf16").expect("standard parse"),
            (24, 8192, 0)
        );

        let plus_smem = "\
ptxas info    : Compiling entry function 'k_plus' for 'sm_120a'\n\
ptxas info    : Function properties for k_plus\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
ptxas info    : Used 32 registers, 8192+32 bytes smem, 360 bytes cmem[0]\n\
ptxas info    : Function properties for _helper_dev_fn\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n";
        assert_eq!(
            parse_ptxas_verbose(plus_smem, "k_plus").expect("plus smem + helper parse"),
            (32, 8224, 0)
        );
    }

    #[test]
    fn rejects_spills_in_entry_or_helper_malformed_smem_and_missing_entry() {
        let helper_spill = "\
ptxas info    : Compiling entry function 'k_ok' for 'sm_120a'\n\
ptxas info    : Function properties for k_ok\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
ptxas info    : Used 16 registers\n\
ptxas info    : Function properties for _helper_spills\n\
    16 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads\n";
        assert!(parse_ptxas_verbose(helper_spill, "k_ok").is_err());

        let bad_smem = "\
ptxas info    : Compiling entry function 'k_bad_smem' for 'sm_120a'\n\
ptxas info    : Function properties for k_bad_smem\n\
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
ptxas info    : Used 16 registers, 8192+ bytes smem\n";
        assert!(parse_ptxas_verbose(bad_smem, "k_bad_smem").is_err());

        assert!(parse_ptxas_verbose(helper_spill, "nonexistent").is_err());
    }
}
