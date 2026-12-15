#!/usr/bin/env python3
"""Smoke test of a running gr00t-h-p150 server. Standard library only, no numpy.

    python3 code/tt_gr00t_h/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 --expect-backend tt \
        --profile accurate --out smoke.json

Collects every failure and prints one line, `PASS ...` or `FAIL ...`; exit code 0 or 1. Checks:
  * `/health` reports ok within `--wait` seconds; `/info` answers with `--expect-backend` and `--profile`;
  * `POST /predict` of the shipped sample ucb_565_00060 (seed 0) returns 200, the documented keys and a finite
    50-step chunk for every action group;
  * the chunk agrees with the sample's fp32 CPU reference (`ucb_565_00060.reference.json`, same seed): worst
    PSM1 position error in mm, worst PSM1 orientation error in degrees, worst gripper error. PSM2 does not move in
    the UCB training data, so its decoded pose carries no physical scale and is not scored here. The default limits
    depend on the backend: near exact for `cpu_fp32`; for `tt`, the held-out thresholds of the frozen end-to-end
    gates (tests/test_e2e_device.gates.json); `--max-pos-mm`, `--max-rot-deg`, `--max-other` override;
  * the same request twice gives the same chunk (a fixed seed is deterministic);
  * a body that is not base64, a missing camera, a missing state key and a wrong state width return 4xx.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "samples" / "ucb_565_00060.json"
REQUIRED_KEYS = ("model", "backend", "profile", "embodiment", "seed", "action_horizon", "actions", "timing_ms")
CPU_LIMITS = {"pos_mm": 0.01, "rot_deg": 0.01, "other": 1e-4}
SCORED = ("psm1_pose", "psm1_gripper", "psm2_gripper")


def tt_limits() -> dict:
    g = json.loads((HERE.parent / "tests" / "test_e2e_device.gates.json").read_text())["gates"]
    return {"pos_mm": g["heldout.psm1_pos_mm_max"]["threshold"], "rot_deg": g["heldout.psm1_rot_deg_max"]["threshold"],
            "other": max(g["heldout.psm1_gripper_abs_max"]["threshold"], g["heldout.psm2_gripper_abs_max"]["threshold"])}


def chunk_shapes(actions: dict) -> dict:
    """{group: (rows, sorted distinct row widths)}: a well-formed chunk has one width per group."""
    return {k: (len(v), sorted({len(row) for row in v})) for k, v in actions.items()}


def errors(actions: dict, ref: dict) -> dict:
    """Worst position (mm, poses in metres), orientation (degrees, quaternion xyzw) and other-group deviation."""
    pos = rot = other = 0.0
    for key, rows in ref.items():
        if key not in SCORED:
            continue
        for a, g in zip(actions[key], rows):
            if len(g) == 7:
                pos = max(pos, 1e3 * math.dist(a[:3], g[:3]))
                dot = abs(sum(x * y for x, y in zip(a[3:], g[3:]))) / (math.hypot(*a[3:]) * math.hypot(*g[3:]))
                rot = max(rot, math.degrees(2 * math.acos(min(1.0, dot))))
            else:
                other = max(other, max(abs(x - y) for x, y in zip(a, g)))
    return {"pos_mm": pos, "rot_deg": rot, "other": other}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=600.0)
    ap.add_argument("--expect-backend", default="tt")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--max-pos-mm", type=float)
    ap.add_argument("--max-rot-deg", type=float)
    ap.add_argument("--max-other", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    fails, res = [], {"url": a.url}
    deadline = time.monotonic() + a.wait
    while client.get(a.url, "/health")[0] != 200:
        if time.monotonic() > deadline:
            print(f"FAIL /health not ok after {a.wait:.0f} s")
            return 1
        time.sleep(5)
    code, info = client.get(a.url, "/info")
    res["info"] = info
    if code != 200:
        fails.append(f"/info {code}")
    if info.get("backend") != a.expect_backend:
        fails.append(f"backend {info.get('backend')!r} != {a.expect_backend!r}")
    if a.profile and info.get("profile") != a.profile:
        fails.append(f"profile {info.get('profile')!r} != {a.profile!r}")

    ref = json.loads(SAMPLE.with_suffix(".reference.json").read_text())
    body = client.build_sample_request(SAMPLE)
    code, out = client.post(a.url, "/predict", body)
    res["predict_status"] = code
    if code != 200:
        fails.append(f"/predict {code}: {str(out)[:200]}")
    else:
        missing = [k for k in REQUIRED_KEYS if k not in out]
        if missing:
            fails.append(f"missing keys {missing}")
        acts = out.get("actions", {})
        if sorted(acts) != sorted(ref["actions"]):
            fails.append(f"action groups {sorted(acts)} != {sorted(ref['actions'])}")
        else:
            shapes = chunk_shapes(acts)
            want = chunk_shapes(ref["actions"])
            finite = all(math.isfinite(x) for v in acts.values() for row in v for x in row)
            if shapes != want or not finite:
                fails.append(f"actions shapes {shapes} (want {want}), finite={finite}")
            else:
                limits = dict(CPU_LIMITS if info.get("backend") == "cpu_fp32" else tt_limits())
                for k, v in (("pos_mm", a.max_pos_mm), ("rot_deg", a.max_rot_deg), ("other", a.max_other)):
                    if v is not None:
                        limits[k] = v
                err = errors(acts, ref["actions"])
                res["reference"] = {"seed": ref["seed"], "errors": err, "limits": limits}
                over = {k: round(err[k], 6) for k in limits if not err[k] <= limits[k]}
                if over:
                    fails.append(f"vs fp32 reference: {over} over {limits}")
        res["timing_ms"] = out.get("timing_ms")
        code2, out2 = client.post(a.url, "/predict", body)
        if code2 != 200 or out2.get("actions") != out.get("actions"):
            fails.append(f"repeat request: {code2}, same chunk {out2.get('actions') == out.get('actions')}")

    cams = list(body["images"])
    state_key = next(iter(body["state"]))
    bad = {"not_base64": {**body, "images": {c: "%%%" for c in cams}},
           "missing_camera": {**body, "images": {}},
           "missing_state_key": {**body, "state": {k: v for k, v in body["state"].items() if k != state_key}},
           "wrong_state_width": {**body, "state": {**body["state"], state_key: body["state"][state_key] + [0.0]}}}
    res["bad_requests"] = {}
    for name, req in bad.items():
        code, _ = client.post(a.url, "/predict", req)
        res["bad_requests"][name] = code
        if not 400 <= code < 500:
            fails.append(f"{name}: {code}, expected 4xx")
    res["fail"] = fails
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(("FAIL " + "; ".join(fails)) if fails else f"PASS {a.url} backend={info.get('backend')} "
          f"profile={info.get('profile')} {json.dumps(res.get('reference'))}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
