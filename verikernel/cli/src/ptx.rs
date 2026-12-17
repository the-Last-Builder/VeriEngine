//! Read the straight-line subset of `ptx_semantics::encoding` without normalizing text.

use verikernel_ptx_semantics::{KernelInst, KernelProgram, KernelStmt, Reg64, RegF32};

fn decimal(text: &str) -> Option<u32> {
    if (text.len() > 1 && text.starts_with('0')) || !text.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn register(text: &str, prefix: &str, count: u32) -> Result<u32, String> {
    text.strip_prefix(prefix)
        .and_then(decimal)
        .filter(|id| *id < count)
        .ok_or_else(|| format!("malformed PTX: expected declared {prefix} register, got {text:?}"))
}

fn address(text: &str) -> Result<&str, String> {
    text.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("malformed PTX: expected bracketed address, got {text:?}"))
}

fn instruction(
    line: &str,
    params: [&str; 2],
    program: &KernelProgram,
) -> Result<KernelInst, String> {
    let rd = |s| register(s, "%rd", program.reg_rd_count).map(|id| Reg64 { id });
    let f = |s| register(s, "%f", program.reg_f_count).map(|id| RegF32 { id });
    let text = line
        .strip_prefix("    ")
        .and_then(|s| s.strip_suffix(';'))
        .ok_or_else(|| format!("malformed PTX instruction: {line:?}"))?;
    let (opcode, operands) = text.split_once(' ').unwrap_or((text, ""));
    let pair = || {
        operands
            .split_once(", ")
            .ok_or_else(|| format!("malformed PTX operands: {line:?}"))
    };
    match opcode {
        "ld.param.u64" => {
            let (dst, src) = pair()?;
            let name = address(src)?;
            let param_id = (0u32..)
                .zip(params)
                .find_map(|(id, p)| (p == name).then_some(id))
                .ok_or_else(|| format!("malformed PTX: unknown parameter {name:?}"))?;
            Ok(KernelInst::LoadParamU64 {
                dst_rd: rd(dst)?,
                param_id,
            })
        }
        "ld.global.f32" => {
            let (dst, src) = pair()?;
            Ok(KernelInst::LdGlobalF32 {
                dst_f: f(dst)?,
                addr_rd: rd(address(src)?)?,
            })
        }
        "st.global.f32" => {
            let (dst, src) = pair()?;
            Ok(KernelInst::StGlobalF32 {
                addr_rd: rd(address(dst)?)?,
                val_f: f(src)?,
            })
        }
        "ret" => Err("malformed PTX: expected exactly one final ret".into()),
        _ => Err(format!("unsupported PTX instruction: {line:?}")),
    }
}

pub(super) fn parse(
    ptx: &str,
    target: &str,
    entry: &str,
    params: [&str; 2],
) -> Result<KernelProgram, String> {
    let [first, second] = params;
    let header = format!(
        ".version 8.7\n.target {target}\n.address_size 64\n.visible .entry {entry}(.param .u64 {first}, .param .u64 {second})\n{{\n"
    );
    let mut body = ptx
        .strip_prefix(&header)
        .ok_or_else(|| format!("malformed PTX or launch mismatch: expected header {header:?}"))?
        .strip_suffix("    ret;\n}\n")
        .ok_or("malformed PTX: expected final ret and closing brace")?;
    let mut program = KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 0,
        reg_f_count: 0,
        body: vec![],
    };
    for (prefix, count) in [
        ("    .reg .pred %p<", &mut program.reg_p_count),
        ("    .reg .b16 %h<", &mut program.reg_h_count),
        ("    .reg .b32 %r<", &mut program.reg_r_count),
        ("    .reg .b64 %rd<", &mut program.reg_rd_count),
        ("    .reg .f32 %f<", &mut program.reg_f_count),
    ] {
        if let Some(rest) = body.strip_prefix(prefix) {
            let (size, tail) = rest
                .split_once(">;\n")
                .ok_or("malformed PTX register declaration")?;
            *count = decimal(size)
                .filter(|n| *n != 0)
                .ok_or("malformed PTX register count")?;
            body = tail;
        }
    }
    if !body.is_empty() && !body.ends_with('\n') {
        return Err("malformed PTX: ret must occupy its own line".into());
    }
    // KernelProgram has an implicit return. Never drop anything after an earlier ret.
    for line in body.split_terminator('\n') {
        let site_id = u32::try_from(program.body.len())
            .map_err(|_| "unsupported PTX: too many instructions")?;
        let inst = instruction(line, params, &program)?;
        program.body.push(KernelStmt::Inst { site_id, inst });
    }
    Ok(program)
}
