"""Warm latency of `POST /predict` on a running server, HTTP client wall, the shipped sample with seed 0. One JSON
row on stdout (and --out). Standard library only.

    python code/scripts/bench_served.py --url http://127.0.0.1:20102 --n 50 --profile accurate --out served.jsonl

--image-format file (default) sends the sample PNG as base64; rgb8 sends its decoded pixels (server skips the decode).
A comma list (`file,rgb8`) alternates the formats request by request, one row per format, so both see the same host
load.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tt_gr00t_h" / "server"))
import client  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "tt_gr00t_h" / "samples" / "ucb_565_00060.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--image-format", default="file", help="file, rgb8, or a comma list of them (interleaved)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    fmts = a.image_format.split(",")
    bodies = {f: client.build_sample_request(SAMPLE, seed=0, image_format=f) for f in fmts}
    ms, server = {f: [] for f in fmts}, {f: [] for f in fmts}
    for i in range(a.warm + a.n):
        for f in fmts:
            t = time.perf_counter()
            code, out = client.post(a.url, "/predict", bodies[f])
            dt = 1e3 * (time.perf_counter() - t)
            if code != 200:
                print(json.dumps({"error": code, "body": str(out)[:300]}))
                return 1
            if i >= a.warm:
                ms[f].append(dt)
                server[f].append(out["timing_ms"])
    for f in fmts:
        s = sorted(ms[f])
        row = {"stage": "served", "profile": a.profile, "image_format": f, "interleaved_with": [g for g in fmts if g != f],
               "n": a.n, "p50_ms": round(statistics.median(s), 2), "p90_ms": round(s[int(0.9 * (len(s) - 1))], 2),
               "min_ms": round(s[0], 2),
               "server_p50_ms": {k: round(statistics.median(t[k] for t in server[f]), 2) for k in server[f][0]
                                 if isinstance(server[f][0][k], (int, float))},
               "date": time.strftime("%Y-%m-%d"), "hardware": "p150a", "tt_metal": "18b718f8"}
        print(json.dumps(row))
        if a.out:
            with a.out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
