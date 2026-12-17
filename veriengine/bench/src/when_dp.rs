//! Exact dynamic-programming solver for minimal contiguous `when` shape intervals
//! and >2× unsampled shape-gap warnings.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One contiguous inclusive `when` shape tile produced by the minimal `when`-interval solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolvedWhenInterval {
    /// Target op name when solved for a specific op group (`None` in standalone DP calls).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_op: Option<String>,
    pub var: String,
    pub min: u64,
    pub max: u64,
    /// Chosen label (`"baseline"` or candidate name).
    pub winner: String,
    pub weighted_cost_us: f64,
}

/// Warning emitted when adjacent sampled shape points jump by more than 2× (unsampled gap).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeGapWarning {
    pub var: String,
    pub low: u64,
    pub high: u64,
    pub ratio: f64,
}

/// Exact DP solver finding the **minimum number of contiguous `when` intervals** covering
/// `1..=var_max` whose total weighted cost stays within `noise_budget_us` of the unconstrained
/// pointwise optimum.
///
/// `sample_points` must be strictly ascending (`x_0 < x_1 < ... < x_{m-1}`), and `candidate_costs`
/// maps each label (including `"baseline"`) to its weighted cost vector of length `m`.
pub fn solve_minimal_when_intervals(
    var: &str,
    var_max: u64,
    sample_points: &[u64],
    candidate_costs: &BTreeMap<String, Vec<f64>>,
    noise_budget_us: f64,
) -> (Vec<SolvedWhenInterval>, Vec<ShapeGapWarning>) {
    let m = sample_points.len();
    if m == 0 || candidate_costs.is_empty() || var_max == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut gaps = Vec::new();
    if sample_points[0] > 2 {
        gaps.push(ShapeGapWarning {
            var: var.to_owned(),
            low: 1,
            high: sample_points[0],
            ratio: sample_points[0] as f64,
        });
    }
    for pair in sample_points.windows(2) {
        if pair[0] > 0 && pair[1] > pair[0].saturating_mul(2) {
            gaps.push(ShapeGapWarning {
                var: var.to_owned(),
                low: pair[0],
                high: pair[1],
                ratio: (pair[1] as f64) / (pair[0] as f64),
            });
        }
    }
    if let Some(&last) = sample_points.last()
        && last > 0
        && var_max > last.saturating_mul(2)
    {
        gaps.push(ShapeGapWarning {
            var: var.to_owned(),
            low: last,
            high: var_max,
            ratio: (var_max as f64) / (last as f64),
        });
    }

    let mut labels: Vec<String> = candidate_costs.keys().cloned().collect();
    labels.sort_by(|a, b| match (a == "baseline", b == "baseline") {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        _ => a.cmp(b),
    });

    let mut best_point = vec![f64::INFINITY; m];
    for (i, slot) in best_point.iter_mut().enumerate() {
        for lbl in &labels {
            if let Some(costs) = candidate_costs.get(lbl)
                && i < costs.len()
            {
                *slot = (*slot).min(costs[i]);
            }
        }
    }

    let mut seg_regret = vec![vec![f64::INFINITY; m]; m];
    let mut seg_cost = vec![vec![0.0f64; m]; m];
    let mut seg_winner = vec![vec![0usize; m]; m];
    for l in 0..m {
        for r in l..m {
            let mut best_r = f64::INFINITY;
            let mut best_c = 0.0f64;
            let mut best_idx = 0usize;
            for (c_idx, lbl) in labels.iter().enumerate() {
                let costs = &candidate_costs[lbl];
                let mut total_c = 0.0f64;
                let mut regret = 0.0f64;
                for (i, &bp) in best_point.iter().enumerate().take(r + 1).skip(l) {
                    let c = costs.get(i).copied().unwrap_or(f64::INFINITY);
                    total_c += c;
                    regret += (c - bp).max(0.0);
                }
                if regret + 1e-12 < best_r {
                    best_r = regret;
                    best_c = total_c;
                    best_idx = c_idx;
                }
            }
            seg_regret[l][r] = best_r;
            seg_cost[l][r] = best_c;
            seg_winner[l][r] = best_idx;
        }
    }

    let mut dp = vec![vec![f64::INFINITY; m + 1]; m + 1];
    let mut split = vec![vec![0usize; m + 1]; m + 1];
    dp[0][0] = 0.0;

    let mut chosen_k = m;
    for k in 1..=m {
        for i in k..=m {
            for j in (k - 1)..i {
                let cand_val = dp[k - 1][j] + seg_regret[j][i - 1];
                if cand_val + 1e-12 < dp[k][i] {
                    dp[k][i] = cand_val;
                    split[k][i] = j;
                }
            }
        }
        if dp[k][m] <= noise_budget_us + 1e-9 {
            chosen_k = k;
            break;
        }
    }

    let mut raw_segs: Vec<(usize, usize, usize)> = Vec::with_capacity(chosen_k);
    let mut cur_i = m;
    for k in (1..=chosen_k).rev() {
        let prev_j = split[k][cur_i];
        raw_segs.push((prev_j, cur_i - 1, seg_winner[prev_j][cur_i - 1]));
        cur_i = prev_j;
    }
    raw_segs.reverse();

    let mut merged: Vec<(usize, usize, usize)> = Vec::new();
    for seg in raw_segs {
        if let Some(last) = merged.last_mut()
            && last.2 == seg.2
        {
            last.1 = seg.1;
        } else {
            merged.push(seg);
        }
    }

    let mut intervals = Vec::with_capacity(merged.len());
    let mut cur_min = 1u64;
    for (idx, &(l, r, winner_idx)) in merged.iter().enumerate() {
        if cur_min > var_max {
            break;
        }
        let is_last = idx + 1 == merged.len();
        let remaining_after = u64::try_from(merged.len() - 1 - idx).unwrap_or(u64::MAX);
        let max_bound = if is_last {
            var_max
        } else {
            let right_pt = sample_points[r];
            let next_pt = sample_points[r + 1];
            let mid = right_pt.saturating_add(next_pt) / 2;
            let upper = var_max.saturating_sub(remaining_after).max(cur_min);
            mid.max(cur_min).min(upper)
        };
        let winner_label = &labels[winner_idx];
        let winner_cost = candidate_costs
            .get(winner_label)
            .map_or(seg_cost[l][r], |costs| costs[l..=r].iter().sum());
        intervals.push(SolvedWhenInterval {
            target_op: None,
            var: var.to_owned(),
            min: cur_min,
            max: max_bound,
            winner: winner_label.clone(),
            weighted_cost_us: winner_cost,
        });
        cur_min = max_bound.saturating_add(1);
    }
    if let Some(last) = intervals.last_mut() {
        last.max = var_max;
    }

    (intervals, gaps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_when_dp_solver_avoids_noise_splits_and_emits_gap_warnings() {
        let pts = vec![1, 2, 4, 16, 64];
        let mut costs = BTreeMap::new();
        costs.insert(
            "baseline".to_owned(),
            vec![100.0, 120.0, 150.0, 400.0, 1200.0],
        );
        costs.insert(
            "cand_small".to_owned(),
            vec![70.0, 85.0, 110.0, 500.0, 1500.0],
        );
        costs.insert(
            "cand_large".to_owned(),
            vec![130.0, 140.0, 170.0, 260.0, 800.0],
        );

        let (intervals, gaps) = solve_minimal_when_intervals("tokens", 128, &pts, &costs, 10.0);
        assert_eq!(intervals.len(), 2);
        assert_eq!((intervals[0].min, intervals[0].max), (1, 10));
        assert_eq!(intervals[0].winner, "cand_small");
        assert_eq!((intervals[1].min, intervals[1].max), (11, 128));
        assert_eq!(intervals[1].winner, "cand_large");

        assert_eq!(gaps.len(), 2);
        assert_eq!((gaps[0].low, gaps[0].high), (4, 16));
        assert_eq!((gaps[1].low, gaps[1].high), (16, 64));

        let (single, _) = solve_minimal_when_intervals("tokens", 128, &pts, &costs, 10_000.0);
        assert_eq!(single.len(), 1);
        assert_eq!((single[0].min, single[0].max), (1, 128));
    }
}
