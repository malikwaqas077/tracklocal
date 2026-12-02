"""Plots and JSON summary for TrackLocal runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .fuse import FusionResult
from .metrics import Metrics, summarise
from .sensors import RunData


def plot_corridor(data: RunData, fusion: FusionResult, ax: plt.Axes | None = None) -> plt.Axes:
    ax = ax or plt.gca()
    ax.plot(data.track.xy[:, 0], data.track.xy[:, 1], "k-", lw=2, label="UP centreline")
    ax.plot(data.down.xy[:, 0], data.down.xy[:, 1], color="0.6", lw=1.5, label="DOWN centreline")
    ax.scatter(data.gps_xy[::8, 0], data.gps_xy[::8, 1], s=8, c="C0", alpha=0.35, label="GPS")
    fused_xy = data.track.point_at(fusion.s_fusion)
    ax.plot(fused_xy[::4, 0], fused_xy[::4, 1], "C3-", lw=1.5, label="Fused track pos")
    lm_xy = np.array([lm.xy for lm in data.landmarks])
    ax.scatter(lm_xy[:, 0], lm_xy[:, 1], marker="^", c="C2", s=50, label="Landmarks", zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Synthetic Derby-area corridor")
    return ax


def plot_along_error(data: RunData, fusion: FusionResult, ax: plt.Axes | None = None) -> plt.Axes:
    ax = ax or plt.gca()
    ax.plot(data.true_s, fusion.s_mapmatch - data.true_s, label="Map-matched GPS", alpha=0.75)
    ax.plot(data.true_s, fusion.s_fusion - data.true_s, label="Multimodal fusion", alpha=0.9)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("True chainage (m)")
    ax.set_ylabel("Along-track error (m)")
    ax.legend(fontsize=8)
    ax.set_title("Along-track localisation error")
    return ax


def plot_defect_errors(data: RunData, fusion: FusionResult, ax: plt.Axes | None = None) -> plt.Axes:
    ax = ax or plt.gca()
    true_def = np.array([h["true_chainage"] for h in data.inspection_hits])
    x = np.arange(len(true_def))
    prior_err = fusion.defect_chainage_prior - true_def
    fused_err = fusion.defect_chainage_fused - true_def
    w = 0.35
    ax.bar(x - w / 2, prior_err, width=w, label="Inspection prior")
    ax.bar(x + w / 2, fused_err, width=w, label="Fused localisation")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(fusion.defect_ids, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Chainage error (m)")
    ax.legend(fontsize=8)
    ax.set_title("Defect localisation error")
    return ax


def save_figures(data: RunData, fusion: FusionResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_corridor(data, fusion, ax)
    fig.tight_layout()
    paths["corridor"] = out_dir / "corridor.png"
    fig.savefig(paths["corridor"], dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    plot_along_error(data, fusion, ax)
    fig.tight_layout()
    paths["along_error"] = out_dir / "along_error.png"
    fig.savefig(paths["along_error"], dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    plot_defect_errors(data, fusion, ax)
    fig.tight_layout()
    paths["defect_errors"] = out_dir / "defect_errors.png"
    fig.savefig(paths["defect_errors"], dpi=140)
    plt.close(fig)

    return paths


def write_results_json(metrics: Metrics, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics.as_dict(), indent=2))


def run_and_save(seed_track: int = 7, seed_run: int = 11, out_root: Path | None = None) -> Metrics:
    from .fuse import particle_filter_fuse
    from .geometry import build_derby_corridor
    from .sensors import simulate_run

    out_root = out_root or Path(__file__).resolve().parents[1]
    results = out_root / "results"
    figs = results / "figures"

    up, down = build_derby_corridor(seed=seed_track)
    data = simulate_run(up, down, seed=seed_run)
    fusion = particle_filter_fuse(data)
    metrics = summarise(data, fusion)
    save_figures(data, fusion, figs)
    write_results_json(metrics, results / "metrics.json")
    return metrics
