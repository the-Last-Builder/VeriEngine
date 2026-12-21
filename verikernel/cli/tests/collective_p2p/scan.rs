//! Decode instruction rows in the CUDA disassembly. Inspect every sibling
//! function as well, even when the entry has no explicit device calls.
fn forbidden(opcode: &str) -> bool {
    let op = opcode.trim_end_matches(';').to_ascii_uppercase();
    let base = op.split('.').next().unwrap_or_default();
    let global = matches!(base.strip_suffix("GMC"), Some("LD" | "ST" | "RED" | "ATOM"));
    global
        || op
            .split("MULTI")
            .skip(1)
            .any(|tail| tail.starts_with("CAST") || tail.starts_with("MEM"))
}

pub(super) fn ptx(text: &str, target: &str, peers: usize) {
    assert!(
        text.lines()
            .any(|s| s.split_whitespace().eq([".target", target]))
    );
    assert!(!text.split_whitespace().any(forbidden));
    assert_eq!(text.matches("st.release.sys.global.u32").count(), peers);
    assert_eq!(text.matches("ld.acquire.sys.global.u32").count(), 4 * peers);
}

fn opcode(line: &str) -> Option<&str> {
    let (pc, body) = line.trim().strip_prefix("/*")?.split_once("*/")?;
    let pc = pc.trim();
    if pc.is_empty() || !pc.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let mut tokens = body.split_whitespace();
    let first = tokens.next()?;
    let mnemonic = if first.starts_with('@') {
        tokens.next()?
    } else {
        first
    };
    mnemonic
        .as_bytes()
        .first()?
        .is_ascii_alphabetic()
        .then(|| mnemonic.trim_end_matches(';'))
}

pub(super) fn sass(text: &str, entry: &str) -> Result<usize, String> {
    let mut selected = false;
    let mut decoded = 0;
    for line in text.lines() {
        if let Some(name) = line.trim().strip_prefix("Function :") {
            selected = name.split_whitespace().next() == Some(entry);
        } else if let Some(op) = opcode(line) {
            if forbidden(op) {
                return Err(format!("forbidden peer instruction {line}"));
            }
            if matches!(op.split('.').next(), Some("LDL" | "STL")) {
                return Err(format!("local memory access {line}"));
            }
            decoded += usize::from(selected);
        }
    }
    if decoded == 0 {
        return Err(format!("no decoded instructions for {entry}"));
    }
    Ok(decoded)
}

#[test]
fn disassembly_requires_the_entry_and_checks_predicated_siblings() {
    let header = "Function : peer_exchange";
    for text in [
        "",
        header,
        "/*0000*/ EXIT ;",
        "Function : another\n/*0020*/ NOP ;",
    ] {
        assert!(sass(text, "peer_exchange").is_err());
    }
    let body = format!("{header}\n/*0020*/ @!P0 LDG.E.STRONG.SYS R0, [R2] ;");
    assert_eq!(sass(&body, "peer_exchange"), Ok(1));
    let sibling = format!("{body}\nFunction : helper\n/*00a0*/ @P1 TMA.MULTICAST ;");
    assert!(sass(&sibling, "peer_exchange").is_err());
    for family in ["LD", "ST", "RED", "ATOM"] {
        assert!(forbidden(&format!("{family}GMC.E.STRONG.SYS")));
    }
    assert!(forbidden(&["multi", "mem.ld"].concat()));
}
