//! Read the straight-line subset of `verikernel_model::encoding` without normalizing text.
//!
//! Reading path: `inspect::inspect` validates launch metadata and parameter bindings, then
//! calls `parse(ptx, target, entry, [first, second])`. The accepted text is exactly the
//! canonical PTX 8.7 encoding (`verikernel_model::encoding::spec_encode_ptx_module`) for a launch
//! with two `.u64` pointer parameters, no shared regions, tensor maps or `maxnreg`, and a body
//! made only of `ld.param.u64`, `ld.global.f32` and `st.global.f32` followed by one final
//! `    ret;\n}\n`. The parser never skips, repairs or normalizes comments, directives, guards,
//! labels, whitespace or unsupported instructions: any deviation is an input error.
//!
//! Representation notes:
//! - `params` are the ordered parameter names from the launch JSON. `ptx::parse` resolves a
//!   `[name]` operand in `ld.param.u64` to its index (`param_id` 0 or 1) in this array; it has
//!   no access to manifest buffer IDs, which are stored separately in `CoreLaunch.params[].kind`.
//! - `KernelProgram` has an implicit return: there is no `KernelStmt::Ret`. The parser consumes
//!   the single canonical final `ret` via `strip_suffix`, so the resulting `body` contains only
//!   `KernelStmt::Inst` entries and `verikernel_model` appends the return when lowering/encoding.
//! - Optional register declarations are accepted only in canonical bank order (%p, %h, %r,
//!   %rd, %f) matching `spec_encode_registers`; each bank is optional, its count must be a
//!   nonzero canonical `u32` decimal, and every used register ID must be below its bank count.
//! - Every body line receives a zero-based `site_id` that must fit `u32`. A body with no
//!   instruction lines (only optional register declarations and the final `ret`) produces an
//!   empty `KernelProgram.body`; nothing here requires at least one instruction. On any error
//!   no partial program is returned.

use verikernel_model::{KernelInst, KernelProgram, KernelStmt, Reg64, RegF32};

// Parse a canonical unsigned decimal spelling for a register ID or bank count. Leading zeros
// on multi-digit values are rejected so text matches canonical encoding output (`%rd1`, not
// `%rd01`) and no two spellings denote the same register; the ASCII-digit check and
// `parse::<u32>` reject non-ASCII bytes and u32 overflow. The single `"0"` is returned as
// `Some(0)` and callers reject it where a nonzero count is required.
fn decimal(text: &str) -> Option<u32> {
    if (text.len() > 1 && text.starts_with('0')) || !text.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

// Resolve `%<prefix><decimal>` against a declared register bank count. The prefix selects the
// bank (`%rd` for 64-bit handles, `%f` for F32 handles), and `id < count` enforces that the
// register was actually declared in the `.reg` header. Out-of-bank references such as `%rd2`
// with count 2 fail here rather than being accepted as an implicitly sized bank.
fn register(text: &str, prefix: &str, count: u32) -> Result<u32, String> {
    text.strip_prefix(prefix)
        .and_then(decimal)
        .filter(|id| *id < count)
        .ok_or_else(|| format!("malformed PTX: expected declared {prefix} register, got {text:?}"))
}

// Require the exact bracketed memory/parameter operand form `[operand]`. No offset arithmetic
// (`[%rd0+4]`), spaces, or additional tokens are accepted; callers decide whether the inner
// token must be a parameter name (`ld.param.u64`) or a declared `%rdN` register (load/store).
fn address(text: &str) -> Result<&str, String> {
    text.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("malformed PTX: expected bracketed address, got {text:?}"))
}

// Parse one canonical instruction line into the corresponding `KernelInst`. The line must have
// exactly four leading spaces, no trailing comment or whitespace, and a final `;`. Splitting the
// operands once on `", "` is deliberate: an extra operand stays attached to the second token and
// is rejected by `register` or `address`, so arity and ordering cannot be loosened silently.
// `ret` is rejected here because only the single final `ret` consumed by `parse` is legal; an
// earlier `ret` would leave following lines in the body while the canonical program has no
// control-flow return statement. `ld.param.u64` maps `[name]` to `param_id` by matching the
// ordered launch `params` array, never to a manifest buffer ID.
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

// Parse the complete canonical text into a zero-based instruction body. The exact header prefix
// binds `.version 8.7`, `.target`, `.address_size 64`, entry name and both `.param .u64` names
// in order; the exact suffix consumes the only `ret;` and closing brace. Anything before the
// header, between body lines, or after the closing brace fails closed.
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
    // `strip_prefix` and `strip_suffix` enforce the full framing without trimming or skipping
    // lines. The suffix removes `    ret;\n}\n` before line parsing so the return is implicit in
    // `KernelProgram`; the `ret` arm in `instruction` still rejects any earlier `ret`, and the
    // suffix check rejects missing, duplicated or wrongly placed final returns.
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
    // Consume each optional register bank at most once in canonical order; `spec_encode_registers`
    // emits omitted banks as nothing and present banks as `    .reg .<type> %<prefix><count>;\n`.
    // Out-of-order, duplicate or extra declarations stay in `body` and fail instruction parsing.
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
    // If the final `ret;` was written on the same line as the previous instruction, the suffix
    // above leaves text that does not end in a newline; require the ret to own a line.
    if !body.is_empty() && !body.ends_with('\n') {
        return Err("malformed PTX: ret must occupy its own line".into());
    }
    // KernelProgram has an implicit return. Never drop anything after an earlier ret.
    // Every remaining line (an empty line also fails) must parse as one of the three supported
    // instructions; the first error aborts the parse. `site_id` is the zero-based index in
    // `program.body` (not a source line number and with no entry for the implicit return).
    for line in body.split_terminator('\n') {
        let site_id = u32::try_from(program.body.len())
            .map_err(|_| "unsupported PTX: too many instructions")?;
        let inst = instruction(line, params, &program)?;
        program.body.push(KernelStmt::Inst { site_id, inst });
    }
    Ok(program)
}
