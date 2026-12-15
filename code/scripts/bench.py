"""Warm latency of one action chunk on the p150, eager and traced, plus the traced == eager bitwise check.

    flock ~/.p150.lock python code/scripts/bench.py --profile accurate --n 50 --out packaging/evidence/speed/p150_accurate.jsonl

Rows (one JSON object per line):
  device_eager    graph only: inputs already on the device -> action buffer, synchronised
  device_parts    the eager graph split at its stages (vision tower, text decoder, VL norm + cross K/V, 4 DiT steps),
                  synchronised after each, p50 per part
  device_replay   execute_trace + synchronize_device, inputs already in the trace buffers
  device_traced   host tensors of the four inputs, copy to the trace buffers, execute_trace, read the actions back
  python          Gr00tH(...) on a camera frame: preprocess + model + decode (traced if --trace)
  bitwise         traced actions == eager actions for every sample (ok: true / false)
Samples: the package sample and the six golden frames' inputs (GR00T_H_GOLDENS), each with a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def summary(ms: list[float]) -> dict:
    s = sorted(ms)
    return {"n": len(s), "p50_ms": round(statistics.median(s), 2), "p90_ms": round(s[int(0.9 * (len(s) - 1))], 2),
            "mean_ms": round(statistics.fmean(s), 2), "min_ms": round(s[0], 2)}


def load_samples(goldens: Path | None) -> list[tuple[str, dict, dict, str]]:
    root = Path(__file__).resolve().parents[1] / "tt_gr00t_h" / "samples"
    out = []
    for js in sorted(root.glob("*.json")):
        if js.name.endswith(".reference.json"):
            continue
        meta = json.loads(js.read_text())
        frames = {cam: np.array(Image.open(root / name).convert("RGB")) for cam, name in meta["images"].items()}
        out.append((js.stem, frames,
                    {k: np.asarray(v, np.float32) for k, v in meta["state"].items()}, meta["instruction"]))
    if goldens is not None:
        for f in sorted(goldens.glob("*.pt")):
            g = torch.load(f)
            frame = np.array(Image.open(f.with_suffix(".png")).convert("RGB"))
            state = {k[len("input.raw_state."):]: v[0, 0].numpy() for k, v in g.items() if k.startswith("input.raw_state.")}
            out.append((f.stem, {"camera_left": frame}, state, g["input.text"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--goldens", type=Path, default=os.environ.get("GR00T_H_GOLDENS"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import ttnn

    from tt_gr00t_h.api import Gr00tH
    from tt_gr00t_h.tt.device import open_p150, resolve_dispatch
    from tt_gr00t_h.tt.pipeline import TRACE_REGION_SIZE

    samples = load_samples(a.goldens)
    rows = []
    base = {"profile": a.profile, "dispatch": resolve_dispatch(), "date": time.strftime("%Y-%m-%d"),
            "hardware": "p150a", "tt_metal": "18b718f8"}
    with open_p150(trace_region_size=TRACE_REGION_SIZE) as mesh:
        t0 = time.perf_counter()
        policy = Gr00tH.from_pretrained(backend="tt", profile=a.profile, device=mesh, traced=True)
        rows.append({**base, "stage": "load", "s": round(time.perf_counter() - t0, 1)})
        tt = policy._tt
        prepared = []
        for name, frames, state, text in samples:
            inputs = policy.processor(frames, state, text)
            noise, _ = Gr00tH.noise(0)
            prepared.append((name, inputs, noise))

        eager = {name: tt.eager(inputs, noise) for name, inputs, noise in prepared}
        name, inputs, noise = prepared[0]
        lay = tt._layout(inputs)
        dev = (*tt.backbone.upload_inputs(inputs.input_ids, inputs.pixel_values), tt.head.upload_noise(noise),
               tt.head.upload_table(tt.head.token_table(inputs.state)))
        ms = []
        for i in range(a.n + 3):
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            x = tt.graph(*dev, lay)
            ttnn.synchronize_device(mesh)
            if i >= 3:
                ms.append(1e3 * (time.perf_counter() - t))
            ttnn.deallocate(x)
        rows.append({**base, "stage": "device_eager", **summary(ms)})

        parts = {k: [] for k in ("vision", "text", "head_prepare", "dit_steps")}
        for i in range(a.n + 3):
            ttnn.synchronize_device(mesh)
            t = [time.perf_counter()]
            tokens, deep = tt.backbone.run_vision(dev[0], lay.backbone)
            ttnn.synchronize_device(mesh)
            t.append(time.perf_counter())
            hs = tt.backbone.run_text(dev[1], tokens, deep, lay.backbone)
            ttnn.synchronize_device(mesh)
            t.append(time.perf_counter())
            ctx = tt.head.prepare(hs, lay.masks, dev[3])
            ttnn.synchronize_device(mesh)
            t.append(time.perf_counter())
            x = tt.head.sample(dev[2], ctx)
            ttnn.synchronize_device(mesh)
            t.append(time.perf_counter())
            for tt_ in (tokens, hs, x):
                ttnn.deallocate(tt_)
            tt.head.release(ctx)
            if i >= 3:
                for k, t0_, t1_ in zip(parts, t, t[1:]):
                    parts[k].append(1e3 * (t1_ - t0_))
        rows.append({**base, "stage": "device_parts", "n": a.n,
                     "p50_ms": {k: round(statistics.median(v), 2) for k, v in parts.items()}})
        for t_ in dev:
            ttnn.deallocate(t_)

        for _, inputs_, noise_ in prepared[:1]:
            tt(inputs_, noise_)  # eager() does not count calls: this first traced call compiles, the next captures
        traced = {name: tt(inputs, noise) for name, inputs, noise in prepared}
        same = {name: bool(torch.equal(traced[name], eager[name])) for name in eager}
        worst = max(float((traced[n] - eager[n]).abs().max()) for n in eager)
        rows.append({**base, "stage": "bitwise", "ok": all(same.values()), "per_sample": same, "max_abs_diff": worst})

        trace = tt._layout(inputs).trace
        ms = []
        for i in range(a.n + 3):
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            ttnn.execute_trace(mesh, trace.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            if i >= 3:
                ms.append(1e3 * (time.perf_counter() - t))
        rows.append({**base, "stage": "device_replay", **summary(ms)})

        ms = []
        for i in range(a.n + 3):
            t = time.perf_counter()
            tt(inputs, noise)
            if i >= 3:
                ms.append(1e3 * (time.perf_counter() - t))
        rows.append({**base, "stage": "device_traced", **summary(ms)})

        name, frames, state, text = samples[0]
        ms, parts = [], []
        for i in range(a.n + 3):
            t = time.perf_counter()
            chunk = policy(frames, state, text, seed=0)
            if i >= 3:
                ms.append(1e3 * (time.perf_counter() - t))
                parts.append(chunk.timing_ms)
        rows.append({**base, "stage": "python", "traced": True, **summary(ms),
                     "parts_p50_ms": {k: round(statistics.median(p[k] for p in parts), 2) for k in parts[0]}})
        policy.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
