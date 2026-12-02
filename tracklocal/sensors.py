"""Synthetic multimodal sensors for a rail inspection run."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Track


@dataclass
class Landmark:
    landmark_id: str
    kind: str
    xy: np.ndarray
    true_chainage: float
    track_id: str


@dataclass
class Defect:
    defect_id: str
    kind: str
    true_chainage: float
    track_id: str
    severity: float


@dataclass
class RunData:
    track: Track
    down: Track
    t: np.ndarray
    true_s: np.ndarray
    true_xy: np.ndarray
    gps_xy: np.ndarray
    speed: np.ndarray
    landmarks: list[Landmark]
    landmark_obs: list[dict]
    defects: list[Defect]
    inspection_hits: list[dict]
    infrastructure: dict


def _landmarks_on_track(track: Track, rng: np.random.Generator) -> list[Landmark]:
    kinds = [
        ("milepost", 400.0),
        ("signal", 650.0),
        ("bridge", 1100.0),
        ("signal", 1550.0),
        ("crossing", 1900.0),
        ("milepost", 2200.0),
        ("signal", 2650.0),
        ("bridge", 3100.0),
        ("signal", 3550.0),
        ("milepost", 3900.0),
    ]
    out: list[Landmark] = []
    for i, (kind, s) in enumerate(kinds):
        # Place slightly off the centreline (mast / structure beside the track)
        heading = float(track.heading_at(s))
        left = np.array([-np.sin(heading), np.cos(heading)])
        offset = 4.5 + rng.uniform(-0.4, 0.4)
        xy = track.point_at(s) + offset * left
        out.append(
            Landmark(
                landmark_id=f"LM{i+1:02d}",
                kind=kind,
                xy=xy,
                true_chainage=float(s),
                track_id=track.track_id,
            )
        )
    return out


def _defects_on_track(track: Track, rng: np.random.Generator, n: int = 12) -> list[Defect]:
    kinds = ["rail_head_check", "squat", "bolt_hole_crack", "weld_defect", "shelling"]
    # Keep clear of ends so localisation windows are valid
    s = np.sort(rng.uniform(250, track.length - 250, size=n))
    out: list[Defect] = []
    for i, si in enumerate(s):
        out.append(
            Defect(
                defect_id=f"DF{i+1:02d}",
                kind=kinds[i % len(kinds)],
                true_chainage=float(si),
                track_id=track.track_id,
                severity=float(rng.uniform(0.3, 0.95)),
            )
        )
    return out


def simulate_run(
    track: Track,
    down: Track,
    seed: int = 11,
    dt: float = 0.2,
) -> RunData:
    """Simulate one inspection pass along the UP line with multimodal observations."""
    rng = np.random.default_rng(seed)
    # Constant-ish speed with mild variation (~55 km/h)
    n_steps = int(track.length / (15.3 * dt)) + 1
    t = np.arange(n_steps) * dt
    speed = 15.3 + 0.6 * np.sin(2 * np.pi * t / 45.0) + rng.normal(0, 0.15, size=n_steps)
    speed = np.clip(speed, 12.0, 18.0)
    true_s = np.cumsum(np.r_[0.0, speed[:-1] * dt])
    true_s = np.clip(true_s, 0, track.length)
    true_xy = track.point_at(true_s)

    # GPS: white noise + slow multipath bias near "bridges" / cuttings
    bias = np.zeros_like(true_xy)
    multipath_zones = [(1000, 1200), (3000, 3200)]
    for s0, s1 in multipath_zones:
        mask = (true_s >= s0) & (true_s <= s1)
        # Slow-changing bias up to ~8–12 m
        phase = (true_s[mask] - s0) / max(s1 - s0, 1)
        bias[mask, 0] = 8.0 * np.sin(2 * np.pi * phase) + 3.0
        bias[mask, 1] = -6.0 * np.cos(2 * np.pi * phase) - 2.0
    gps_xy = true_xy + bias + rng.normal(0, 2.8, size=true_xy.shape)

    landmarks = _landmarks_on_track(track, rng)
    defects = _defects_on_track(track, rng)

    # Proximity-imagery landmark observations when within ~55 m
    landmark_obs: list[dict] = []
    for i, (si, xy, ti) in enumerate(zip(true_s, true_xy, t)):
        for lm in landmarks:
            rel = lm.xy - xy
            rng_m = float(np.linalg.norm(rel))
            if rng_m > 55.0:
                continue
            bearing = float(np.arctan2(rel[1], rel[0]))
            landmark_obs.append(
                {
                    "t": float(ti),
                    "step": i,
                    "landmark_id": lm.landmark_id,
                    "kind": lm.kind,
                    "range_m": rng_m + float(rng.normal(0, 0.8)),
                    "bearing_rad": bearing + float(rng.normal(0, np.deg2rad(3.0))),
                    "true_chainage": lm.true_chainage,
                }
            )

    # Inspection "hits": coarse GPS tag at detection time (noisy chainage proxy)
    inspection_hits: list[dict] = []
    for d in defects:
        # Find nearest sample to true defect chainage
        k = int(np.argmin(np.abs(true_s - d.true_chainage)))
        # Detector timing jitter ± a few metres of travel
        jitter_s = float(rng.normal(0, 4.5))
        approx_xy = gps_xy[k] + rng.normal(0, 1.5, size=2)
        inspection_hits.append(
            {
                "defect_id": d.defect_id,
                "kind": d.kind,
                "severity": d.severity,
                "t": float(t[k]),
                "step": k,
                "gps_xy": approx_xy,
                "reported_chainage_prior": float(true_s[k] + jitter_s),
                "true_chainage": d.true_chainage,
            }
        )

    # Infrastructure GIS slice: sleeper index every 0.7 m + asset table
    sleeper_s = np.arange(0, track.length, 0.7)
    infrastructure = {
        "sleeper_chainage": sleeper_s,
        "assets": [
            {"asset_id": lm.landmark_id, "kind": lm.kind, "chainage": lm.true_chainage}
            for lm in landmarks
        ],
        "switches": [
            {"switch_id": "SW1", "chainage": 1750.0},
            {"switch_id": "SW2", "chainage": 2800.0},
        ],
    }

    return RunData(
        track=track,
        down=down,
        t=t,
        true_s=true_s,
        true_xy=true_xy,
        gps_xy=gps_xy,
        speed=speed,
        landmarks=landmarks,
        landmark_obs=landmark_obs,
        defects=defects,
        inspection_hits=inspection_hits,
        infrastructure=infrastructure,
    )
