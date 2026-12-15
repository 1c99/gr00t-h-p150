#!/usr/bin/env python3
"""Quickstart: the model card's Python snippet on the shipped sample observation.

    pip install -e .                       # once, from the repo root; the tt backend also needs ttnn (tt-metal)
    python examples/quickstart.py [--backend tt|cpu_fp32] [--profile accurate|fast] [--seed 0]

Writes examples/output/quickstart.json: the 50-step action chunk for one observation of the UCB debridement task
(code/tt_gr00t_h/samples/ucb_565_00060.*, Open-H, CC-BY-4.0). `--backend cpu_fp32` runs the fp32 CPU reference on any
machine. The weights come from the Hub (nvidia/GR00T-H-N1.7, Qwen/Qwen3-VL-2B-Instruct config and tokenizer) at the
pinned revisions, or from GR00T_H_WEIGHTS_DIR and GR00T_H_QWEN_DIR.
"""
import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "code" / "tt_gr00t_h" / "samples" / "ucb_565_00060.json"
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="tt", choices=("tt", "cpu_fp32"))
ap.add_argument("--profile", default="accurate", choices=("accurate", "fast"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
args = ap.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
sample = json.loads(SAMPLE.read_text())

# --- the model card snippet --------------------------------------------------------------------------------------
from tt_gr00t_h import Gr00tH
from tt_gr00t_h.tt.device import open_p150

frame = np.asarray(Image.open(SAMPLE.parent / "ucb_565_00060.png").convert("RGB"))   # left endoscope frame
state = {k: np.asarray(v, np.float32) for k, v in sample["state"].items()}            # joints, jaws, PSM poses
with open_p150() if args.backend == "tt" else contextlib.nullcontext() as device:
    policy = Gr00tH.from_pretrained(backend=args.backend, profile=args.profile, device=device)
    chunk = policy({"camera_left": frame}, state, "surgical_debridement", seed=args.seed)
print(chunk.actions["psm1_pose"][:3])        # (50, 7): absolute xyz (m) + quaternion xyzw, first 3 steps
# ------------------------------------------------------------------------------------------------------------------

(out_dir / "quickstart.json").write_text(json.dumps({
    "backend": args.backend, "profile": args.profile, "seed": chunk.seed, "timing_ms": chunk.timing_ms,
    "actions": {k: np.asarray(v).tolist() for k, v in chunk.actions.items()}}) + "\n")
print(f"-> {out_dir / 'quickstart.json'}")
