"""End-to-end run on the p150 through `Gr00tH.__call__` (tt_gr00t_h/e2e.py) for the gate and held-out splits plus
the negative controls; one JSON per profile. The first green run of each profile is what freeze_gates.py freezes.

    flock ~/.p150.lock python code/scripts/e2e_device.py --profile accurate --goldens ~/data/gr00t-h-p150/goldens \
        --out packaging/evidence/p150/e2e.accurate.json [--trace] [--perturb 0.05]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--perturb", type=float, default=0.0, help="relative weight noise (negative control)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from tt_gr00t_h.api import Gr00tH
    from tt_gr00t_h.e2e import negative_controls, run_split
    from tt_gr00t_h.tt.device import open_p150, resolve_dispatch
    from tt_gr00t_h.tt.pipeline import TRACE_REGION_SIZE

    report = {"profile": a.profile, "traced": a.trace, "perturb": a.perturb, "dispatch": resolve_dispatch(),
              "hardware": "p150a", "tt_metal": "18b718f8", "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "reference": "upstream GR00T-H fp32 CPU goldens, same noise"}
    with open_p150(trace_region_size=TRACE_REGION_SIZE if a.trace else 0) as mesh:
        policy = Gr00tH.from_pretrained(backend="tt", profile=a.profile, device=mesh, traced=a.trace, perturb=a.perturb)
        if a.trace:  # compile, then capture, on the first gate observation
            from tt_gr00t_h.e2e import golden_observation, score

            first = golden_observation(sorted(a.goldens.glob("gate_*.pt"))[0])
            score(policy, first)
            score(policy, first)
        for split in ("gate", "heldout"):
            report[split] = run_split(policy, a.goldens, split)
            print(split, json.dumps(report[split]["worst"]), flush=True)
        if not a.perturb:
            report["negative_controls"] = negative_controls(policy, a.goldens)
            print("negative", json.dumps(report["negative_controls"]), flush=True)
        policy.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
