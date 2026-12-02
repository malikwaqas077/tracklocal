"""Map-matching and multimodal particle-filter fusion along track chainage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Track
from .sensors import RunData


@dataclass
class FusionResult:
    s_mapmatch: np.ndarray
    s_fusion: np.ndarray
    cross_track_gps: np.ndarray
    weights_landmark: np.ndarray
    defect_chainage_prior: np.ndarray
    defect_chainage_fused: np.ndarray
    defect_ids: list[str]


def map_match_gps(track: Track, gps_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Snap GPS samples to the track centreline; return chainage and cross-track error."""
    s, _along, cross = track.project(gps_xy)
    return s, cross


def _landmark_chainage_measurement(
    track: Track,
    vehicle_xy_hyp: np.ndarray,
    obs: dict,
    landmarks_by_id: dict,
) -> float | None:
    """Back out an implied vehicle chainage from a range/bearing landmark observation."""
    lm = landmarks_by_id.get(obs["landmark_id"])
    if lm is None:
        return None
    # Predicted landmark position from vehicle hypothesis + measured range/bearing
    # We instead use: vehicle ≈ landmark - range * unit(bearing)
    bearing = obs["bearing_rad"]
    r = obs["range_m"]
    vehicle_est = lm.xy - r * np.array([np.cos(bearing), np.sin(bearing)])
    s, _, cross = track.project(vehicle_est)
    if abs(cross) > 12.0:
        return None
    return float(s)


def particle_filter_fuse(
    data: RunData,
    n_particles: int = 400,
    seed: int = 21,
) -> FusionResult:
    """1-D particle filter on chainage, fusing motion, map-matched GPS and landmarks."""
    rng = np.random.default_rng(seed)
    track = data.track
    n = len(data.t)
    dt = float(data.t[1] - data.t[0]) if n > 1 else 0.2

    s_mm, cross = map_match_gps(track, data.gps_xy)

    # Index landmark observations by step
    obs_by_step: dict[int, list[dict]] = {}
    for obs in data.landmark_obs:
        obs_by_step.setdefault(obs["step"], []).append(obs)
    landmarks_by_id = {lm.landmark_id: lm for lm in data.landmarks}

    # Init particles around first map-matched fix
    particles = s_mm[0] + rng.normal(0, 8.0, size=n_particles)
    particles = np.clip(particles, 0, track.length)
    weights = np.ones(n_particles) / n_particles

    s_fusion = np.zeros(n)
    landmark_weight_mass = np.zeros(n)

    gps_sigma = 6.0  # metres along-track for map-matched GPS likelihood
    motion_sigma = 0.8  # process noise on speed integration

    for i in range(n):
        if i > 0:
            # Motion update using measured speed (odometry-like) with noise
            particles = particles + data.speed[i - 1] * dt + rng.normal(0, motion_sigma, size=n_particles)
            particles = np.clip(particles, 0, track.length)

        # GPS likelihood (map-matched chainage)
        innov = s_mm[i] - particles
        log_w = -0.5 * (innov / gps_sigma) ** 2

        # Landmark likelihoods
        lm_mass = 0.0
        for obs in obs_by_step.get(i, []):
            meas = _landmark_chainage_measurement(track, None, obs, landmarks_by_id)
            if meas is None:
                continue
            lm_sigma = 3.5
            log_w = log_w - 0.5 * ((meas - particles) / lm_sigma) ** 2
            lm_mass += 1.0
        landmark_weight_mass[i] = lm_mass

        # Numerically stable weight update
        log_w = log_w - np.max(log_w)
        weights = np.exp(log_w)
        weights /= weights.sum() + 1e-15

        # Estimate
        s_fusion[i] = float(np.average(particles, weights=weights))

        # Systematic resample when effective N is low
        n_eff = 1.0 / (np.sum(weights**2) + 1e-15)
        if n_eff < n_particles * 0.5:
            positions = (np.arange(n_particles) + rng.uniform()) / n_particles
            cdf = np.cumsum(weights)
            idx = np.searchsorted(cdf, positions)
            particles = particles[idx]
            weights = np.ones(n_particles) / n_particles

    # Defect localisation: project inspection GPS onto fused chainage trajectory
    defect_ids = [h["defect_id"] for h in data.inspection_hits]
    prior = np.array([h["reported_chainage_prior"] for h in data.inspection_hits], dtype=float)
    fused = np.zeros(len(data.inspection_hits))
    for j, h in enumerate(data.inspection_hits):
        step = h["step"]
        # Use fused vehicle chainage at detection time, plus small residual from prior
        # Blend: mostly fusion trajectory, lightly pull toward inspection prior
        fused[j] = 0.85 * s_fusion[step] + 0.15 * prior[j]
        # Also snap using the hit's GPS against the track as a third cue
        s_hit, _, _ = track.project(np.asarray(h["gps_xy"], dtype=float))
        fused[j] = 0.7 * fused[j] + 0.3 * float(s_hit)

    return FusionResult(
        s_mapmatch=s_mm,
        s_fusion=s_fusion,
        cross_track_gps=cross,
        weights_landmark=landmark_weight_mass,
        defect_chainage_prior=prior,
        defect_chainage_fused=fused,
        defect_ids=defect_ids,
    )
