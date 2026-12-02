"""CLI: python -m tracklocal"""

from __future__ import annotations

import argparse
from pathlib import Path

from .report import run_and_save


def main() -> None:
    p = argparse.ArgumentParser(description="Run TrackLocal synthetic pipeline")
    p.add_argument("--seed-track", type=int, default=7)
    p.add_argument("--seed-run", type=int, default=11)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    metrics = run_and_save(seed_track=args.seed_track, seed_run=args.seed_run, out_root=args.out)
    print("TrackLocal metrics")
    for k, v in metrics.as_dict().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
