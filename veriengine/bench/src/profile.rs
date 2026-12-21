//! Pure-CPU objective CUPTI timing summary: per-op hotspots, inter-kernel idle bubbles,
//! and multi-lane overlap factor.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Pure-CPU kernel execution record (decoupled from `veriengine-cuda` so analysis runs on any host).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileKernelEvent {
    pub program_name: Option<String>,
    pub call_idx: Option<usize>,
    pub op_name: Option<String>,
    pub lane: Option<usize>,
    pub kernel_name: String,
    pub start_ns: u64,
    pub end_ns: u64,
}

impl ProfileKernelEvent {
    /// Duration of this kernel execution in nanoseconds.
    #[must_use]
    pub const fn duration_ns(&self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
}

/// Aggregated execution time hotspot for one `StepGraph` op (or raw kernel name).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpHotspotSummary {
    pub op_name: String,
    pub invocations: usize,
    pub total_ns: u64,
    pub mean_ns: f64,
    pub share_of_busy_pct: f64,
}

/// Individual idle GPU gap observed between consecutive active execution intervals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelBubble {
    pub prev_call_idx: Option<usize>,
    pub prev_op: String,
    pub next_call_idx: Option<usize>,
    pub next_op: String,
    pub gap_ns: u64,
}

/// Structured objective CUPTI summary report (hotspots, idle bubbles, and multi-lane overlap).
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub kernel_count: usize,
    pub total_gpu_span_ns: u64,
    pub active_union_ns: u64,
    pub sum_kernel_ns: u64,
    pub total_bubble_ns: u64,
    pub bubble_pct: f64,
    /// Ratio `sum_kernel_ns / active_union_ns` (`> 1.0` indicates real multi-lane overlap).
    pub overlap_factor: f64,
    pub op_hotspots: Vec<OpHotspotSummary>,
    pub top_bubbles: Vec<KernelBubble>,
}

/// Summarizes attributed kernel timing records from a single continuous segment.
pub fn analyze_profile(events: &[ProfileKernelEvent]) -> ProfileSummary {
    analyze_profile_segments(&[events])
}

/// Summarizes multiple independent CUPTI trace segments (for example, one per benchmark bucket)
/// without counting idle wall-clock gaps *between* separate segments as intra-step GPU bubbles.
pub fn analyze_profile_segments(segments: &[&[ProfileKernelEvent]]) -> ProfileSummary {
    let mut kernel_count = 0usize;
    let mut total_gpu_span_ns = 0u64;
    let mut active_union_ns = 0u64;
    let mut sum_kernel_ns = 0u64;
    let mut top_bubbles: Vec<KernelBubble> = Vec::new();
    let mut by_op: BTreeMap<String, (usize, u64)> = BTreeMap::new();

    for seg in segments {
        let mut valid: Vec<&ProfileKernelEvent> = seg
            .iter()
            .filter(|e| e.end_ns >= e.start_ns && e.start_ns > 0)
            .collect();
        if valid.is_empty() {
            continue;
        }
        valid.sort_by_key(|e| (e.start_ns, e.end_ns));

        let min_start = valid.iter().map(|e| e.start_ns).min().unwrap_or(0);
        let max_end = valid.iter().map(|e| e.end_ns).max().unwrap_or(0);
        total_gpu_span_ns = total_gpu_span_ns.saturating_add(max_end.saturating_sub(min_start));
        kernel_count += valid.len();

        let seg_sum: u64 = valid.iter().map(|e| e.duration_ns()).sum();
        sum_kernel_ns = sum_kernel_ns.saturating_add(seg_sum);

        let mut cur_start = valid[0].start_ns;
        let mut cur_end = valid[0].end_ns;
        let mut cur_end_ev = valid[0];

        for &ev in &valid[1..] {
            if ev.start_ns > cur_end {
                active_union_ns = active_union_ns.saturating_add(cur_end.saturating_sub(cur_start));
                let gap_ns = ev.start_ns.saturating_sub(cur_end);
                top_bubbles.push(KernelBubble {
                    prev_call_idx: cur_end_ev.call_idx,
                    prev_op: cur_end_ev
                        .op_name
                        .clone()
                        .unwrap_or_else(|| cur_end_ev.kernel_name.clone()),
                    next_call_idx: ev.call_idx,
                    next_op: ev.op_name.clone().unwrap_or_else(|| ev.kernel_name.clone()),
                    gap_ns,
                });
                cur_start = ev.start_ns;
                cur_end = ev.end_ns;
                cur_end_ev = ev;
            } else if ev.end_ns > cur_end {
                cur_end = ev.end_ns;
                cur_end_ev = ev;
            }
        }
        active_union_ns = active_union_ns.saturating_add(cur_end.saturating_sub(cur_start));

        for &ev in &valid {
            let key = ev.op_name.clone().unwrap_or_else(|| ev.kernel_name.clone());
            let dur = ev.duration_ns();
            let entry = by_op.entry(key).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(dur);
        }
    }

    if kernel_count == 0 {
        return ProfileSummary::default();
    }

    let total_bubble_ns = total_gpu_span_ns.saturating_sub(active_union_ns);
    let bubble_pct = if total_gpu_span_ns > 0 {
        (total_bubble_ns as f64) * 100.0 / (total_gpu_span_ns as f64)
    } else {
        0.0
    };
    let overlap_factor = if active_union_ns > 0 {
        (sum_kernel_ns as f64) / (active_union_ns as f64)
    } else {
        1.0
    };

    top_bubbles.sort_by_key(|a| std::cmp::Reverse(a.gap_ns));
    top_bubbles.truncate(10);

    let denom_ns = sum_kernel_ns.max(1) as f64;
    let mut op_hotspots: Vec<OpHotspotSummary> = by_op
        .into_iter()
        .map(|(op_name, (invocations, total_ns))| OpHotspotSummary {
            op_name,
            invocations,
            total_ns,
            mean_ns: (total_ns as f64) / (invocations.max(1) as f64),
            share_of_busy_pct: (total_ns as f64) * 100.0 / denom_ns,
        })
        .collect();
    op_hotspots.sort_by(|a, b| {
        b.total_ns
            .cmp(&a.total_ns)
            .then_with(|| a.op_name.cmp(&b.op_name))
    });

    ProfileSummary {
        kernel_count,
        total_gpu_span_ns,
        active_union_ns,
        sum_kernel_ns,
        total_bubble_ns,
        bubble_pct,
        overlap_factor,
        op_hotspots,
        top_bubbles,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(op: &str, call_idx: usize, start_ns: u64, end_ns: u64) -> ProfileKernelEvent {
        ProfileKernelEvent {
            program_name: Some("main".to_owned()),
            call_idx: Some(call_idx),
            op_name: Some(op.to_owned()),
            lane: Some(0),
            kernel_name: format!("k_{op}"),
            start_ns,
            end_ns,
        }
    }

    #[test]
    fn profile_summary_computes_hotspots_bubbles_and_overlap() {
        let events = vec![
            ev("proj", 0, 1_000, 5_000),
            ev("act", 1, 8_000, 10_000),
            ev("side", 2, 9_000, 11_000),
        ];
        let rep = analyze_profile(&events);
        assert_eq!(rep.kernel_count, 3);
        assert_eq!(rep.total_gpu_span_ns, 10_000);
        assert_eq!(rep.active_union_ns, 7_000);
        assert_eq!(rep.sum_kernel_ns, 8_000);
        assert_eq!(rep.total_bubble_ns, 3_000);
        assert!(rep.overlap_factor > 1.1);
        assert_eq!(rep.op_hotspots[0].op_name, "proj");
        assert_eq!(rep.top_bubbles.len(), 1);
        assert_eq!(rep.top_bubbles[0].gap_ns, 3_000);
    }

    #[test]
    fn profile_segments_exclude_inter_segment_pauses() {
        let seg_a = vec![ev("op0", 0, 1_000, 3_000), ev("op1", 1, 3_500, 5_500)];
        let seg_b = vec![
            ev("op0", 0, 10_000_000, 10_002_000),
            ev("op1", 1, 10_002_500, 10_004_500),
        ];
        let rep = analyze_profile_segments(&[&seg_a, &seg_b]);
        assert_eq!(rep.kernel_count, 4);
        assert_eq!(rep.total_gpu_span_ns, 9_000);
        assert_eq!(rep.total_bubble_ns, 1_000);
        assert_eq!(rep.top_bubbles.len(), 2);
    }
}
