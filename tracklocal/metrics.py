"""Error metrics for localisation and defect placement."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .fuse import FusionResult
from .sensors import RunData


@dataclass
class Metrics:
    gps_horizontal_rmse_m: float
    mapmatch_along_rmse_m: float
    fusion_along_rmse_m: float
    fusion_along_mae_m: float
    fusion_along_p95_m: float
    defect_prior_mae_m: float
    defect_fused_mae_m: float
    n_samples: int
    n_landmarks: int
    n_landmark_obs: int
    n_defects: int
    improvement_vs_mapmatch_pct: float
    defect_improvement_pct: float

    def as_dict(self) -> dict:
        return asdict(self)


def summarise(data: RunData, fusion: FusionResult) -> Metrics:
    mm_err = fusion.s_mapmatch - data.true_s
    fu_err = fusion.s_fusion - data.true_s
    gps_horiz = np.linalg.norm(data.gps_xy - data.true_xy, axis=1)

    true_def = np.array([h["true_chainage"] for h in data.inspection_hits], dtype=float)
    prior_mae = float(np.mean(np.abs(fusion.defect_chainage_prior - true_def)))
    fused_mae = float(np.mean(np.abs(fusion.defect_chainage_fused - true_def)))

    mm_rmse = float(np.sqrt(np.mean(mm_err**2)))
    fu_rmse = float(np.sqrt(np.mean(fu_err**2)))

    return Metrics(
        gps_horizontal_rmse_m=float(np.sqrt(np.mean(gps_horiz**2))),
        mapmatch_along_rmse_m=mm_rmse,
        fusion_along_rmse_m=fu_rmse,
        fusion_along_mae_m=float(np.mean(np.abs(fu_err))),
        fusion_along_p95_m=float(np.percentile(np.abs(fu_err), 95)),
        defect_prior_mae_m=prior_mae,
        defect_fused_mae_m=fused_mae,
        n_samples=len(data.t),
        n_landmarks=len(data.landmarks),
        n_landmark_obs=len(data.landmark_obs),
        n_defects=len(data.defects),
        improvement_vs_mapmatch_pct=float(100.0 * (1.0 - fu_rmse / max(mm_rmse, 1e-9))),
        defect_improvement_pct=float(100.0 * (1.0 - fused_mae / max(prior_mae, 1e-9))),
    )
