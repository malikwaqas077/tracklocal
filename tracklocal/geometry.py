"""Track centreline geometry: chainage ↔ easting/northing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Track:
    """Piecewise-linear track centreline in a local ENU frame (metres)."""

    xy: np.ndarray  # (N, 2) easting, northing
    chainage: np.ndarray  # (N,) metres from start
    track_id: str = "UP"

    def __post_init__(self) -> None:
        object.__setattr__(self, "xy", np.asarray(self.xy, dtype=float))
        object.__setattr__(self, "chainage", np.asarray(self.chainage, dtype=float))

    @property
    def length(self) -> float:
        return float(self.chainage[-1])

    def point_at(self, s: float | np.ndarray) -> np.ndarray:
        """Interpolate ENU position at chainage s (metres)."""
        s = np.asarray(s, dtype=float)
        e = np.interp(s, self.chainage, self.xy[:, 0])
        n = np.interp(s, self.chainage, self.xy[:, 1])
        out = np.stack([e, n], axis=-1)
        return out

    def heading_at(self, s: float | np.ndarray) -> np.ndarray:
        """Track heading (radians, east=0, north=π/2) at chainage s."""
        s = np.asarray(s, dtype=float)
        ds = 0.5
        p0 = self.point_at(np.clip(s - ds, 0, self.length))
        p1 = self.point_at(np.clip(s + ds, 0, self.length))
        d = p1 - p0
        return np.arctan2(d[..., 1], d[..., 0])

    def project(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project points onto the polyline.

        Returns chainage s, along-track residual (signed), cross-track residual (signed).
        """
        xy = np.asarray(xy, dtype=float)
        single = xy.ndim == 1
        if single:
            xy = xy.reshape(1, 2)

        segs = self.xy[1:] - self.xy[:-1]
        seg_len = np.linalg.norm(segs, axis=1)
        seg_len = np.maximum(seg_len, 1e-9)
        tangents = segs / seg_len[:, None]
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

        best_s = np.zeros(len(xy))
        best_along = np.zeros(len(xy))
        best_cross = np.zeros(len(xy))
        best_d2 = np.full(len(xy), np.inf)

        for i, (p0, t, n, L, s0) in enumerate(
            zip(self.xy[:-1], tangents, normals, seg_len, self.chainage[:-1])
        ):
            rel = xy - p0
            u = rel @ t
            u_clamped = np.clip(u, 0.0, L)
            closest = p0 + u_clamped[:, None] * t
            d2 = np.sum((xy - closest) ** 2, axis=1)
            better = d2 < best_d2
            best_d2[better] = d2[better]
            best_s[better] = s0 + u_clamped[better]
            best_along[better] = u[better] - u_clamped[better]
            # signed cross-track: positive to the left of travel direction
            best_cross[better] = (rel[better] * n).sum(axis=1)

        if single:
            return best_s[0], best_along[0], best_cross[0]
        return best_s, best_along, best_cross


def build_derby_corridor(seed: int = 7) -> tuple[Track, Track]:
    """Synthetic ~4.2 km double-track corridor loosely inspired by Derby approaches.

    Coordinates are a local ENU frame centred near an invented yard, not real OSGB.
    """
    rng = np.random.default_rng(seed)
    # Smooth S-curve corridor with a gentle curve and a tighter bend
    s = np.linspace(0, 4200, 421)
    e = 0.35 * s + 180 * np.sin(2 * np.pi * s / 4200) + 40 * np.sin(2 * np.pi * s / 1400)
    n = 0.92 * s + 120 * (1 - np.cos(2 * np.pi * s / 4200)) + 25 * np.sin(2 * np.pi * s / 2100)
    # Small random wiggle so projection is non-trivial, then re-smooth lightly
    e = e + rng.normal(0, 0.4, size=s.shape)
    n = n + rng.normal(0, 0.4, size=s.shape)
    # Recompute true chainage along the polyline
    xy = np.stack([e, n], axis=1)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    up = Track(xy=xy, chainage=d, track_id="UP")

    # Down line: parallel offset ~3.4 m to the right of travel
    headings = up.heading_at(up.chainage)
    right = np.stack([np.sin(headings), -np.cos(headings)], axis=1)
    down_xy = up.xy + 3.4 * right
    down_d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(down_xy, axis=0), axis=1))]
    down = Track(xy=down_xy, chainage=down_d, track_id="DOWN")
    return up, down
