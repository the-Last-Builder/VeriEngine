//! Unified machine-friendly CLI output contract (`PASS` / `FAIL` / `INCONCLUSIVE`).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Final verification/command verdict with fixed process exit codes.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Verdict {
    Pass,
    Fail,
    Inconclusive,
}

impl Verdict {
    /// Process exit code mandated by the CLI output contract.
    pub const fn exit_code(self) -> i32 {
        match self {
            Verdict::Pass => 0,
            Verdict::Fail => 1,
            Verdict::Inconclusive => 2,
        }
    }

    /// Canonical leading token on the final output line.
    pub const fn token(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Inconclusive => "INCONCLUSIVE",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.token())
    }
}

/// One structured fact line emitted to stdout (`<section> · <fields> · <duration>`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactLine {
    pub section: String,
    pub fields: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

impl FactLine {
    /// Creates a new fact line for `section` with optional caller-measured duration in milliseconds.
    pub fn new(section: impl Into<String>, duration_ms: Option<u64>) -> Self {
        Self {
            section: section.into(),
            fields: BTreeMap::new(),
            duration_ms,
        }
    }

    /// Inserts a `key=value` field deterministically (ordered by `BTreeMap`).
    pub fn field(mut self, key: impl Into<String>, value: impl fmt::Display) -> Self {
        self.fields.insert(key.into(), value.to_string());
        self
    }

    /// Formats this fact line according to `<section> · <fields> · <duration>`.
    pub fn format_line(&self) -> String {
        let mut parts = Vec::with_capacity(3);
        parts.push(self.section.clone());
        if !self.fields.is_empty() {
            let joined: Vec<String> = self
                .fields
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            parts.push(joined.join(" "));
        }
        if let Some(ms) = self.duration_ms {
            parts.push(format_duration_ms(ms));
        }
        parts.join(" · ")
    }
}

/// Complete structured report produced by a verification or CLI command.
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommandReport {
    pub command: String,
    pub verdict: Verdict,
    pub summary: String,
    pub facts: Vec<FactLine>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration_ms: Option<u64>,
    pub details: serde_json::Value,
}

impl CommandReport {
    /// Formats the human/agent-readable stdout stream:
    /// one structured fact per line, ending with `<VERDICT> · <summary> [· <duration>]`.
    pub fn format_text(&self) -> String {
        let mut lines = Vec::with_capacity(self.facts.len() + 1);
        for fact in &self.facts {
            lines.push(fact.format_line());
        }
        let mut final_parts = vec![self.verdict.token().to_owned(), self.summary.clone()];
        if let Some(ms) = self.total_duration_ms {
            final_parts.push(format_duration_ms(ms));
        }
        lines.push(final_parts.join(" · "));
        lines.join("\n")
    }

    /// Serializes the complete structured report as pretty-printed JSON (`--json` / `--out`).
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Formats a millisecond duration concisely (`42ms` or `1.23s`).
pub fn format_duration_ms(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else {
        format!("{:.2}s", (ms as f64) / 1000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_exit_codes_and_text_contract() {
        assert_eq!(Verdict::Pass.exit_code(), 0);
        assert_eq!(Verdict::Fail.exit_code(), 1);
        assert_eq!(Verdict::Inconclusive.exit_code(), 2);

        let report = CommandReport {
            command: "test".to_owned(),
            verdict: Verdict::Pass,
            summary: "mean_kl=0.00012 <= threshold=0.00045".to_owned(),
            facts: vec![
                FactLine::new("baseline", Some(12))
                    .field("rows", 16)
                    .field("tier", "smoke"),
                FactLine::new("kl", Some(1450))
                    .field("mean", "0.000120")
                    .field("flips", 0),
            ],
            total_duration_ms: Some(1462),
            details: serde_json::json!({"ok": true}),
        };

        let text = report.format_text();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "baseline · rows=16 tier=smoke · 12ms");
        assert_eq!(lines[1], "kl · flips=0 mean=0.000120 · 1.45s");
        assert!(lines[2].starts_with("PASS · "));
        assert!(lines[2].ends_with(" · 1.46s"));
    }
}
