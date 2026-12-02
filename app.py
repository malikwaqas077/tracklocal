"""TrackLocal dashboard: multimodal rail localisation on a synthetic corridor.

    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from tracklocal.fuse import particle_filter_fuse
from tracklocal.geometry import build_derby_corridor
from tracklocal.metrics import summarise
from tracklocal.report import plot_along_error, plot_corridor, plot_defect_errors
from tracklocal.sensors import simulate_run

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="TrackLocal", layout="wide")


@st.cache_resource
def load_run(seed_track: int, seed_run: int, n_particles: int):
    up, down = build_derby_corridor(seed=seed_track)
    data = simulate_run(up, down, seed=seed_run)
    fusion = particle_filter_fuse(data, n_particles=n_particles, seed=21)
    metrics = summarise(data, fusion)
    return data, fusion, metrics


st.title("TrackLocal")
st.caption(
    "Multimodal track-level localisation for rail defect placement · synthetic Derby-area "
    "corridor · self-initiated demo by Waqas Ahmad for the University of Derby × Sperry Rail KTP"
)

with st.sidebar:
    st.header("Run controls")
    seed_track = st.number_input("Corridor seed", 0, 999, 7)
    seed_run = st.number_input("Sensor seed", 0, 999, 11)
    n_particles = st.slider("Particle count", 100, 800, 400, 50)
    st.markdown(
        "All data is **synthetic**. GPS multipath, landmark detections and inspection "
        "hits are invented. This is a methods demo, not a Sperry product or real network model."
    )

data, fusion, metrics = load_run(int(seed_track), int(seed_run), int(n_particles))

saved = ROOT / "results" / "metrics.json"
cached = json.loads(saved.read_text()) if saved.exists() else None

t1, t2, t3, t4 = st.tabs(
    ["1 · Corridor & sensors", "2 · Localisation", "3 · Defect placement", "4 · Limits"]
)

with t1:
    st.subheader("One inspection pass on a double-track corridor")
    c = st.columns(4)
    c[0].metric("Corridor length", f"{data.track.length/1000:.2f} km")
    c[1].metric("GPS samples", f"{metrics.n_samples}")
    c[2].metric("Landmarks", f"{metrics.n_landmarks}")
    c[3].metric("Defects", f"{metrics.n_defects}")

    left, right = st.columns([1.2, 1])
    with left:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        plot_corridor(data, fusion, ax)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Modalities fused**")
        st.markdown(
            """
            1. **GPS** — noisy fixes with multipath bias near bridges  
            2. **Proximity imagery** — range/bearing to trackside landmarks  
            3. **Infrastructure GIS** — track centreline + asset chainages  
            4. **Inspection outputs** — coarse defect hits to re-localise  
            """
        )
        st.markdown("**Landmark catalogue**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": lm.landmark_id,
                        "kind": lm.kind,
                        "chainage_m": round(lm.true_chainage, 1),
                    }
                    for lm in data.landmarks
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

with t2:
    st.subheader("Along-track positioning")
    c = st.columns(4)
    c[0].metric("GPS horizontal RMSE", f"{metrics.gps_horizontal_rmse_m:.2f} m")
    c[1].metric("Map-matched GPS RMSE", f"{metrics.mapmatch_along_rmse_m:.2f} m")
    c[2].metric("Fusion RMSE", f"{metrics.fusion_along_rmse_m:.2f} m")
    c[3].metric("vs map-match", f"{metrics.improvement_vs_mapmatch_pct:.0f}% better")

    fig, ax = plt.subplots(figsize=(10, 3.8))
    plot_along_error(data, fusion, ax)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "Map-matching snaps each GPS fix to the centreline independently. The particle "
        "filter keeps a chainage belief, advances it with speed, and updates from "
        "map-matched GPS plus landmark-implied chainage when imagery fires."
    )
    if cached:
        st.caption(
            f"Checked-in baseline (`results/metrics.json`): fusion RMSE "
            f"{cached.get('fusion_along_rmse_m', '—')} m on default seeds."
        )

with t3:
    st.subheader("Automated defect localisation")
    c = st.columns(3)
    c[0].metric("Prior MAE", f"{metrics.defect_prior_mae_m:.2f} m")
    c[1].metric("Fused MAE", f"{metrics.defect_fused_mae_m:.2f} m")
    c[2].metric("Improvement", f"{metrics.defect_improvement_pct:.0f}%")

    fig, ax = plt.subplots(figsize=(10, 3.8))
    plot_defect_errors(data, fusion, ax)
    st.pyplot(fig)
    plt.close(fig)

    true_def = np.array([h["true_chainage"] for h in data.inspection_hits])
    table = pd.DataFrame(
        {
            "defect": fusion.defect_ids,
            "kind": [h["kind"] for h in data.inspection_hits],
            "true_m": np.round(true_def, 1),
            "prior_m": np.round(fusion.defect_chainage_prior, 1),
            "fused_m": np.round(fusion.defect_chainage_fused, 1),
            "prior_err_m": np.round(fusion.defect_chainage_prior - true_def, 2),
            "fused_err_m": np.round(fusion.defect_chainage_fused - true_def, 2),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)

with t4:
    st.subheader("What this is / is not")
    st.markdown(
        """
        **Is:** a small, honest prototype of the *idea* behind the Derby × Sperry Rail KTP —
        fuse GPS, imagery, GIS and inspection outputs for track-level positioning and
        defect localisation.

        **Is not:** a digital twin of a real railway, a foundation-model vision stack, or a
        claim about Sperry's production accuracy. Landmarks are oracle-associated (no CV
        detector). The particle filter is 1-D along chainage, not a full 3-D pose estimator.
        Multipath zones are hand-placed.

        **Where I'd take it next on the KTP:** learned landmark detectors on proximity
        imagery, GNSS/INS tight coupling, switch-aware track selection on the DOWN line,
        and calibration against instrumented Sperry runs with surveyed ground truth.
        """
    )
