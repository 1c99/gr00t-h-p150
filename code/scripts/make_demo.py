#!/usr/bin/env python3
"""Render media/ from the shipped sample observation through the Python API, and write media/ATTRIBUTION.md.

    python code/scripts/make_demo.py --backend cpu_fp32                    # any machine with the weights
    python code/scripts/make_demo.py --backend tt --profile accurate       # needs ttnn and a p150

One image: the sample's left endoscope frame next to the predicted 50-step tool-tip paths of both arms (x-y in the
robot frame, and z over the chunk), with the fp32 CPU reference's paths dashed when the backend is tt. No camera
calibration ships with the dataset, so the paths are drawn in robot coordinates, not projected onto the frame.
Pillow and numpy only.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "code" / "tt_gr00t_h" / "samples" / "ucb_565_00060.json"
MEDIA = REPO / "media"
COLORS = {"psm1_pose": (230, 90, 40), "psm2_pose": (40, 140, 230)}
PANEL = 480


def polyline(draw, pts, color, dashed=False):
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        if not dashed or i % 2 == 0:
            draw.line([a, b], fill=color, width=3)


def panels(chunks: list[dict]) -> Image.Image:
    """Top: x-y paths, bottom: z over the 50 steps; one shared scale for every chunk."""
    img = Image.new("RGB", (PANEL, 2 * PANEL), "white")
    d = ImageDraw.Draw(img)
    xy = np.concatenate([np.asarray(c[k])[:, :2] for c in chunks for k in COLORS])
    z = np.concatenate([np.asarray(c[k])[:, 2] for c in chunks for k in COLORS])
    lo, span = xy.min(0), max(float((xy.max(0) - xy.min(0)).max()), 1e-4)
    zlo, zspan = float(z.min()), max(float(z.max() - z.min()), 1e-4)
    pad = 40
    for n, c in enumerate(chunks):
        for k, color in COLORS.items():
            a = np.asarray(c[k])
            p = [(pad + (x - lo[0]) / span * (PANEL - 2 * pad), PANEL - pad - (y - lo[1]) / span * (PANEL - 2 * pad))
                 for x, y in a[:, :2]]
            polyline(d, p, color, dashed=n > 0)
            t = [(pad + i / (len(a) - 1) * (PANEL - 2 * pad), 2 * PANEL - pad - (v - zlo) / zspan * (PANEL - 2 * pad))
                 for i, v in enumerate(a[:, 2])]
            polyline(d, t, color, dashed=n > 0)
    d.text((pad, 10), f"x-y path, {1e3 * span:.1f} mm across (PSM1 orange, PSM2 blue; PSM2 is idle in this episode)", fill="black")
    d.text((pad, PANEL + 10), f"z over 50 steps, {1e3 * zspan:.1f} mm range", fill="black")
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="cpu_fp32", choices=("tt", "cpu_fp32"))
    ap.add_argument("--profile", default="accurate")
    a = ap.parse_args()

    from tt_gr00t_h import Gr00tH
    from tt_gr00t_h.tt.device import open_p150

    s = json.loads(SAMPLE.read_text())
    frame_path = SAMPLE.parent / s["images"]["camera_left"]
    frame = np.asarray(Image.open(frame_path).convert("RGB"))
    state = {k: np.asarray(v, np.float32) for k, v in s["state"].items()}
    with open_p150() if a.backend == "tt" else contextlib.nullcontext() as device:
        policy = Gr00tH.from_pretrained(backend=a.backend, profile=a.profile, device=device)
        chunk = policy({"camera_left": frame}, state, s["instruction"], seed=s["seed"])
    chunks = [chunk.actions]
    if a.backend == "tt":
        chunks.append(json.loads(SAMPLE.with_suffix(".reference.json").read_text())["actions"])
    left = Image.fromarray(frame).resize((2 * PANEL * frame.shape[1] // frame.shape[0], 2 * PANEL))
    out = Image.new("RGB", (left.width + PANEL, 2 * PANEL), "white")
    out.paste(left, (0, 0))
    out.paste(panels(chunks), (left.width, 0))
    MEDIA.mkdir(exist_ok=True)
    name = f"actions_{a.backend}_{a.profile}.png" if a.backend == "tt" else "actions_cpu_fp32.png"
    out.save(MEDIA / name, optimize=True)
    size = (MEDIA / name).stat().st_size
    (MEDIA / "ATTRIBUTION.md").write_text(f"""# media/: sources and licences

| file | source | licence | changes | size | rendered with |
|---|---|---|---|---|---|
| `{name}` | `code/tt_gr00t_h/samples/{frame_path.name}` (Open-H `nvidia/PhysicalAI-Robotics-Open-H-Embodiment` @ `e29dda7cabf2a2626634c7822db27695553ae523`, UCB debridement, episode 565, frame 60) | CC-BY-4.0 | frame resized; predicted 50-step tool-tip paths of both arms drawn beside it in robot coordinates{", fp32 CPU reference dashed" if a.backend == "tt" else ""} | {size} bytes, sha256 `{hashlib.sha256((MEDIA / name).read_bytes()).hexdigest()}` | `code/scripts/make_demo.py`, backend `{a.backend}`, profile `{a.profile}`, seed {s["seed"]}, {time.strftime("%Y-%m-%d")}{" on one p150" if a.backend == "tt" else " on the CPU"} |

Research use only. These images are not for diagnosis or for controlling a robot.
""")
    print(f"-> {MEDIA / name}")


if __name__ == "__main__":
    main()
