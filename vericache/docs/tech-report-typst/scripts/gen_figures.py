#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=1.26",
# ]
# ///
"""Data-driven vector figure generator for the VeriCache Technical Report.

Reads directly from `experiments/results/*/results.jsonl` (zero hardcoded numbers),
uses TeX Gyre Pagella when available from the system, the Cobalt/Teal/Slate palette, and exports
lossless SVG figures into `docs/tech-report-typst/figures/`.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPORT_DIR = pathlib.Path(__file__).resolve().parent.parent
REPO_ROOT = REPORT_DIR.parent.parent
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
FIG_DIR = REPORT_DIR / "figures"

# Scheme A: Cobalt & Slate (matches main.typ)
VC_BLUE = "#1D4ED8"
MC_TEAL = "#0F766E"
LM_AMBER = "#D97706"
BASE_SLATE = "#64748B"
ALERT_RED = "#B91C1C"
GRID_GRAY = "#E2E8F0"
SPINE_GRAY = "#334155"
TEXT_DARK = "#0F172A"


def configure_style() -> None:
    """Set publication-grade matplotlib defaults."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "svg.fonttype": "path",
            "axes.edgecolor": SPINE_GRAY,
            "axes.linewidth": 0.75,
            "axes.labelcolor": TEXT_DARK,
            "axes.titlecolor": TEXT_DARK,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.4,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_jsonl_by_system(run_id: str) -> dict[str, dict[str, Any]]:
    path = RESULTS_DIR / run_id / "results.jsonl"
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out[rec["system"]] = rec
    return out


def style_open_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID_GRAY, linewidth=0.6, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=3, width=0.7, color=SPINE_GRAY)


def add_bar_labels(
    ax: plt.Axes,
    bars: Any,
    fmt: str,
    color: str,
    *,
    bold: bool = False,
    fontsize: float = 7.0,
    padding: float = 2.0,
) -> None:
    ax.bar_label(
        bars,
        fmt=fmt,
        padding=padding,
        color=color,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
    )


def build_fig1_hero() -> pathlib.Path:
    conv_open = load_jsonl_by_system("e2e_full_conv_modeA_1p3t")
    conv_cls = load_jsonl_by_system("e2e_full_conv_modeB_1p3t")
    agent_cls = load_jsonl_by_system("e2e_full_toolagent_modeB_1p3t")

    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.20), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.76, wspace=0.31)

    # --- Panel (a): Closed-Loop Throughput (req/s, higher is better) ---
    ax = axes[0]
    style_open_axes(ax)
    x = np.arange(2)
    w = 0.25
    vc_tput = [conv_cls["vericache"]["req_per_s"], agent_cls["vericache"]["req_per_s"]]
    mc_tput = [conv_cls["mooncake_native"]["req_per_s"], agent_cls["mooncake_native"]["req_per_s"]]
    bl_tput = [conv_cls["baseline"]["req_per_s"], agent_cls["baseline"]["req_per_s"]]

    b_vc = ax.bar(x - w, vc_tput, width=w * 0.90, color=VC_BLUE, label="VeriCache", zorder=3)
    b_mc = ax.bar(x, mc_tput, width=w * 0.90, color=MC_TEAL, label="Mooncake", zorder=3)
    b_bl = ax.bar(x + w, bl_tput, width=w * 0.90, color=BASE_SLATE, label="vLLM Baseline", zorder=3)

    add_bar_labels(ax, b_vc, "%.2f", VC_BLUE, bold=True, fontsize=6.6)
    add_bar_labels(ax, b_mc, "%.2f", MC_TEAL, fontsize=6.6)
    add_bar_labels(ax, b_bl, "%.2f", BASE_SLATE, fontsize=6.6)

    ax.set_xticks(x, ["Conv.\n(12k)", "Agent\n(24k)"])
    ax.set_ylabel("Requests / s")
    ax.set_ylim(0, 4.6)
    ax.set_title(r"(a) Closed-loop throughput ($\uparrow$)", fontsize=8.5, pad=7)

    # --- Panel (b): Open-Loop Latency on Full Conv. (s, lower is better) ---
    ax = axes[1]
    style_open_axes(ax)
    x = np.arange(2)
    vc_lat = [conv_open["vericache"]["ttft_p50_ms"] / 1000.0, conv_open["vericache"]["e2e_p50_ms"] / 1000.0]
    mc_lat = [conv_open["mooncake_native"]["ttft_p50_ms"] / 1000.0, conv_open["mooncake_native"]["e2e_p50_ms"] / 1000.0]
    bl_lat = [conv_open["baseline"]["ttft_p50_ms"] / 1000.0, conv_open["baseline"]["e2e_p50_ms"] / 1000.0]

    b_vc = ax.bar(x - w, vc_lat, width=w * 0.90, color=VC_BLUE, zorder=3)
    b_mc = ax.bar(x, mc_lat, width=w * 0.90, color=MC_TEAL, zorder=3)
    b_bl = ax.bar(x + w, bl_lat, width=w * 0.90, color=BASE_SLATE, zorder=3)

    add_bar_labels(ax, b_vc, "%.1f", VC_BLUE, bold=True, fontsize=6.8)
    add_bar_labels(ax, b_mc, "%.1f", MC_TEAL, fontsize=6.8)
    add_bar_labels(ax, b_bl, "%.1f", BASE_SLATE, fontsize=6.8)

    ax.set_xticks(x, ["TTFT\nP50", "E2E\nP50"])
    ax.set_ylabel("P50 Latency (s)")
    ax.set_ylim(0, 50)
    ax.set_title(r"(b) Open-loop latency, Conv. ($\downarrow$)", fontsize=8.5, pad=7)

    # --- Panel (c): Server Host CPU (%, lower is better) ---
    ax = axes[2]
    style_open_axes(ax)
    x = np.arange(3)
    w3 = 0.26
    vc_cpu = [
        conv_open["vericache"]["server_cpu_pct"],
        conv_cls["vericache"]["server_cpu_pct"],
        agent_cls["vericache"]["server_cpu_pct"],
    ]
    mc_cpu = [
        conv_open["mooncake_native"]["server_cpu_pct"],
        conv_cls["mooncake_native"]["server_cpu_pct"],
        agent_cls["mooncake_native"]["server_cpu_pct"],
    ]
    bl_cpu = [
        conv_open["baseline"]["server_cpu_pct"],
        conv_cls["baseline"]["server_cpu_pct"],
        agent_cls["baseline"]["server_cpu_pct"],
    ]

    b_vc = ax.bar(x - w3, vc_cpu, width=w3 * 0.88, color=VC_BLUE, zorder=3)
    b_mc = ax.bar(x, mc_cpu, width=w3 * 0.88, color=MC_TEAL, zorder=3)
    b_bl = ax.bar(x + w3, bl_cpu, width=w3 * 0.88, color=BASE_SLATE, zorder=3)

    add_bar_labels(ax, b_vc, "%.0f", VC_BLUE, bold=True, fontsize=6.2)
    add_bar_labels(ax, b_mc, "%.0f", MC_TEAL, fontsize=6.2)
    add_bar_labels(ax, b_bl, "%.0f", BASE_SLATE, fontsize=6.2)

    ax.set_xticks(x, ["Conv.\nOpen", "Conv.\nClosed", "Agent\nClosed"])
    ax.set_ylabel("Host CPU (%)")
    ax.set_ylim(0, 425)
    ax.set_title(r"(c) Server host CPU ($\downarrow$)", fontsize=8.5, pad=7)

    # Shared top legend
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=3,
        frameon=False,
        handlelength=1.1,
        handleheight=0.75,
        columnspacing=1.6,
    )
    leg.get_texts()[0].set_fontweight("bold")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig1_hero.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out


def main() -> None:
    configure_style()
    p1 = build_fig1_hero()
    print(f"Generated {p1}")


if __name__ == "__main__":
    main()
