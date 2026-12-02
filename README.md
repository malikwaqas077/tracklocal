# TrackLocal

**Multimodal track-level localisation for rail defect placement.**  
Walkthrough video: [docs/TrackLocal_Demo_Waqas_Ahmad.mp4](docs/TrackLocal_Demo_Waqas_Ahmad.mp4) · dashboard: `streamlit run app.py`

A self-initiated demo built for the University of Derby × Sperry Rail KTP
(*AI and Data Scientist (Railway Industry)*, ref 0357-26). All data is **synthetic**:
the corridor, GPS multipath, trackside landmarks and inspection hits are invented and
placed in a local ENU frame loosely inspired by a Derby-area approach — not a real
network, and not Sperry Rail data.

TrackLocal takes one inspection pass along a ~4.2 km double-track corridor and fuses:

1. **GPS** — noisy fixes with multipath bias near bridges  
2. **Proximity imagery** — range/bearing observations of trackside landmarks  
3. **Infrastructure GIS** — track centreline, sleeper index, asset chainages  
4. **Inspection outputs** — coarse defect hits that need re-localisation  

```
GPS + speed ──► map-match to centreline ──► particle filter on chainage ──► fused pose
proximity imagery (landmarks) ──────────────┘                              │
GIS centreline / assets ─────────────────────┘                              ▼
inspection hits ─────────────────────────────────────────────► defect chainage
```

## Results (default seeds)

From `python -m tracklocal` (also in `results/metrics.json`):

| Metric | Value |
|---|---|
| GPS horizontal RMSE | 4.60 m |
| Map-matched GPS along-track RMSE | 3.03 m |
| Multimodal fusion along-track RMSE | **1.85 m** (39% better than map-match) |
| Fusion along-track p95 \|error\| | 4.04 m |
| Defect localisation MAE | 3.61 m prior → **1.50 m** fused (58% better) |
| Scale | 4.2 km corridor, 1,386 samples, 10 landmarks, 12 defects |

Re-run to refresh figures and JSON:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m tracklocal
pytest -q
streamlit run app.py
```

## Why it is built this way

The KTP brief asks for AI that **combines GPS, proximity imagery, railway infrastructure
data and inspection outputs** to improve **track-level positioning** and **automated
defect localisation**. TrackLocal keeps that pipeline small enough to explain in an
interview, with honest baselines:

| Stage | What it does |
|---|---|
| Geometry | Piecewise-linear UP/DOWN centrelines; chainage ↔ ENU; signed cross-track projection |
| Sensors | Synthetic GPS (white noise + multipath zones), landmark range/bearing, inspection priors |
| Map-match | Independent snap of each GPS fix to the centreline |
| Fusion | 1-D particle filter on chainage: motion from speed, updates from map-matched GPS and landmark-implied chainage |
| Defects | Re-localise each inspection hit using fused vehicle chainage + hit GPS projection |

## Limits (please read)

- Synthetic everything — no claim about operational Sperry accuracy.  
- Landmark IDs are known (no trained detector / foundation model on imagery).  
- Filter is chainage-only; track selection at switches is not solved.  
- Multipath zones are scripted, not estimated from skyline or IMU.  

Those gaps are intentional scope cuts for a public demo. On the KTP they are the work.

## Layout

```
tracklocal/          core library (geometry, sensors, fuse, metrics, report)
app.py               Streamlit dashboard
tests/               pytest suite
results/             metrics.json + figures from python -m tracklocal
.github/workflows/   CI
```

## Licence

MIT — © 2026 Waqas Ahmad
