"""Warm latency of `POST /predict` on a running server, HTTP client wall, the shipped sample with seed 0. One JSON
row on stdout (and --out). Standard library only.

    python code/scripts/bench_served.py --url http://127.0.0.1:20102 --n 50 --profile accurate --out served.jsonl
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
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    body = client.build_sample_request(SAMPLE, seed=0)
    ms, server = [], []
    for i in range(a.warm + a.n):
        t = time.perf_counter()
        code, out = client.post(a.url, "/predict", body)
        dt = 1e3 * (time.perf_counter() - t)
        if code != 200:
            print(json.dumps({"error": code, "body": str(out)[:300]}))
            return 1
        if i >= a.warm:
            ms.append(dt)
            server.append(out["timing_ms"])
    s = sorted(ms)
    row = {"stage": "served", "profile": a.profile, "n": a.n, "p50_ms": round(statistics.median(s), 2),
           "p90_ms": round(s[int(0.9 * (len(s) - 1))], 2), "min_ms": round(s[0], 2),
           "server_p50_ms": {k: round(statistics.median(t[k] for t in server), 2) for k in server[0]
                             if isinstance(server[0][k], (int, float))},
           "date": time.strftime("%Y-%m-%d"), "hardware": "p150a", "tt_metal": "18b718f8"}
    print(json.dumps(row))
    if a.out:
        with a.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
