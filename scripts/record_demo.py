"""Record a captioned walkthrough of TrackLocal (screenshots + ffmpeg).

    streamlit run app.py --server.port 8640 --server.headless true
    python scripts/record_demo.py docs/TrackLocal_Demo_Waqas_Ahmad.mp4
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:8640"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "docs" / "TrackLocal_Demo_Waqas_Ahmad.mp4"
TMP = OUT.parent / "_video_tmp"
W, H = 1440, 900
M = json.loads((ROOT / "results" / "metrics.json").read_text())

OVERLAY_JS = """
([kind, title, sub]) => {
  let el = document.getElementById('tl-cap');
  if (!el) { el = document.createElement('div'); el.id = 'tl-cap'; document.body.appendChild(el); }
  if (kind === 'none') { el.style.display = 'none'; return; }
  if (kind === 'card') {
    el.style.cssText = 'display:flex;position:fixed;inset:0;z-index:2147483647;background:linear-gradient(135deg,#0f2742,#1f4e79);' +
      'color:#fff;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:60px;' +
      'font-family:Segoe UI,Arial,sans-serif;';
    el.innerHTML = '<div style="font-size:52px;font-weight:700;margin-bottom:22px">' + title + '</div>' +
                   '<div style="font-size:26px;line-height:1.5;max-width:1150px;opacity:.93">' + sub + '</div>';
  } else {
    el.style.cssText = 'display:block;position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:2147483647;width:1150px;' +
      'background:rgba(15,39,66,.94);color:#fff;padding:16px 26px;border-radius:12px;max-width:1150px;' +
      'font-family:Segoe UI,Arial,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,.35);';
    el.innerHTML = '<div style="font-size:15px;letter-spacing:.08em;text-transform:uppercase;color:#9cc3ea;margin-bottom:6px">' +
                   title + '</div><div style="font-size:22px;line-height:1.45">' + sub + '</div>';
  }
}
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)

    frames: list[tuple[Path, float]] = []

    with sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": W, "height": H})
        page.goto(URL)
        page.get_by_text("One inspection pass").wait_for(timeout=180_000)
        page.wait_for_timeout(2000)

        def snap(kind, title="", sub="", hold=3.0):
            page.evaluate(OVERLAY_JS, [kind, title, sub])
            page.wait_for_timeout(400)
            path = TMP / f"frame_{len(frames):03d}.png"
            page.screenshot(path=str(path), full_page=False)
            frames.append((path, hold))
            page.wait_for_timeout(200)

        def tab(name):
            page.get_by_role("tab", name=name).click()
            page.wait_for_timeout(1600)

        snap(
            "card",
            "TrackLocal",
            "Multimodal track-level localisation for rail defect placement"
            "<br><br><span style='font-size:22px'>A self-initiated demo by <b>Waqas Ahmad</b><br>"
            "for the University of Derby × Sperry Rail KTP (ref 0357-26)"
            "<br><br>Synthetic Derby-area corridor · invented GPS, landmarks and defects</span>",
            5.0,
        )

        snap(
            "bar",
            "Step 1 · The corridor and sensors",
            f"A {M['n_samples']:,}-sample inspection pass on a 4.2 km double-track corridor, "
            f"with {M['n_landmarks']} trackside landmarks and {M['n_defects']} defects. "
            "GPS, proximity imagery, GIS and inspection hits are fused.",
            5.5,
        )
        page.mouse.wheel(0, 350)
        page.wait_for_timeout(800)
        snap(
            "bar",
            "Step 1 · Corridor map",
            "UP/DOWN centrelines, GPS samples, fused track position and landmark catalogue.",
            4.5,
        )

        tab("2 · Localisation")
        snap(
            "bar",
            "Step 2 · Along-track positioning",
            f"Map-matched GPS RMSE {M['mapmatch_along_rmse_m']:.2f} m → fusion "
            f"{M['fusion_along_rmse_m']:.2f} m ({M['improvement_vs_mapmatch_pct']:.0f}% better) "
            "via a particle filter on chainage.",
            6.0,
        )

        tab("3 · Defect placement")
        snap(
            "bar",
            "Step 3 · Automated defect localisation",
            f"Prior MAE {M['defect_prior_mae_m']:.2f} m → fused "
            f"{M['defect_fused_mae_m']:.2f} m ({M['defect_improvement_pct']:.0f}% better).",
            6.0,
        )
        page.mouse.wheel(0, 420)
        page.wait_for_timeout(800)
        snap(
            "bar",
            "Step 3 · Per-defect errors",
            "Each inspection hit re-localised using the fused vehicle trajectory and hit GPS.",
            4.5,
        )

        tab("4 · Limits")
        snap(
            "bar",
            "Step 4 · Honest limits",
            "Synthetic data, known landmark IDs, chainage-only filter, scripted multipath. "
            "Next on the KTP: learned detectors, GNSS/INS, switch-aware tracks, Sperry ground truth.",
            6.0,
        )

        snap(
            "card",
            "github.com/malikwaqas077/tracklocal",
            "Python · particle filter · map-matching · Streamlit · pytest · CI · v0.1.0"
            "<br><br><span style='font-size:22px'>Built for Derby × Sperry Rail"
            "<br><br>Waqas Ahmad · malikwaqas077@gmail.com</span>",
            5.0,
        )
        b.close()

    # Build concat list for ffmpeg
    list_path = TMP / "frames.txt"
    lines = []
    for path, dur in frames:
        lines.append(f"file '{path}'")
        lines.append(f"duration {dur:.2f}")
    # last frame must be repeated for concat demuxer
    lines.append(f"file '{frames[-1][0]}'")
    list_path.write_text("\n".join(lines) + "\n")

    ffm = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffm,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-vf",
            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            "-crf",
            "22",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(OUT),
        ],
        check=True,
    )
    shutil.rmtree(TMP, ignore_errors=True)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB", "frames", len(frames))


if __name__ == "__main__":
    main()
