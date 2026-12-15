#!/usr/bin/env python3
"""Cut the shipped sample from an Open-H UCB debridement episode and write its fp32 CPU reference.

    python code/scripts/make_sample_refs.py --dataset <open-h>/Surgical/ucberkeley/debridement_lerobot \
        --episode 565 --frame 60 --seed 0      # GR00T_H_WEIGHTS_DIR / GR00T_H_QWEN_DIR or the Hub

Writes code/tt_gr00t_h/samples/ucb_<episode>_<frame>.png (the left camera frame, unchanged), .json (state of that
frame, instruction, seed) and .reference.json (the cpu_fp32 backend's action chunk for that seed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SAMPLES = Path(__file__).resolve().parents[1] / "tt_gr00t_h" / "samples"
VIDEO_KEY = "observation.images.left"


def decode_frame(video: Path, index: int) -> np.ndarray:
    import av

    with av.open(str(video)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i == index:
                return frame.to_ndarray(format="rgb24")
    raise IndexError(f"{video}: frame {index} past the end")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--episode", type=int, default=565)
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import pandas as pd
    from PIL import Image

    from tt_gr00t_h import __version__
    from tt_gr00t_h.api import Gr00tH

    row = pd.read_parquet(a.dataset / f"data/chunk-000/episode_{a.episode:06d}.parquet").iloc[a.frame]
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (a.dataset / "meta/tasks.jsonl").open()}
    cart = np.asarray(row["observation.cartesian_state"], np.float32)
    joints = np.asarray(row["observation.state"], np.float32)
    state = {"psm1_joints": joints[0:7], "psm1_gripper": cart[7:8], "psm2_joints": joints[7:14],
             "psm2_gripper": cart[15:16], "psm1_pose": cart[0:7], "psm2_pose": cart[8:15]}
    frame = decode_frame(a.dataset / f"videos/chunk-000/{VIDEO_KEY}/episode_{a.episode:06d}.mp4", a.frame)
    stem = f"ucb_{a.episode}_{a.frame:05d}"
    png = SAMPLES / f"{stem}.png"
    Image.fromarray(frame).save(png)
    sample = {"images": {"camera_left": png.name}, "instruction": tasks[int(row["task_index"])], "seed": a.seed,
              "state": {k: v.tolist() for k, v in state.items()},
              "source": {"dataset": "nvidia/PhysicalAI-Robotics-Open-H-Embodiment",
                         "revision": "e29dda7cabf2a2626634c7822db27695553ae523",
                         "subset": "Surgical/ucberkeley/debridement_lerobot", "episode": a.episode,
                         "frame": a.frame, "camera": VIDEO_KEY, "licence": "CC-BY-4.0"}}
    (SAMPLES / f"{stem}.json").write_text(json.dumps(sample, indent=1) + "\n")

    policy = Gr00tH.from_pretrained(backend="cpu_fp32")
    chunk = policy({"camera_left": frame}, state, sample["instruction"], seed=a.seed)
    ref = {"backend": "cpu_fp32", "package_version": __version__, "embodiment": policy.embodiment, "seed": chunk.seed,
           "png_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
           "actions": {k: np.asarray(v, np.float32).tolist() for k, v in chunk.actions.items()},
           "normalized": np.asarray(chunk.normalized[:, : policy.processor.emb.action_width], np.float32).tolist()}
    (SAMPLES / f"{stem}.reference.json").write_text(json.dumps(ref) + "\n")
    print(stem, {k: np.asarray(v).shape for k, v in chunk.actions.items()}, chunk.timing_ms)


if __name__ == "__main__":
    main()
