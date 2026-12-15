"""Per-stage PCC / NRMSE of the TTNN port against the upstream fp32 goldens on the p150 (tt_gr00t_h/stage_check.py).
Run under the card lock.

    python code/scripts/stage_device.py --data ~/data/gr00t-h-p150 --goldens ~/data/gr00t-h-p150/goldens \
        --profile accurate --mode isolated --out packaging/evidence/p150/stages.isolated.accurate.json [--perturb 0.05]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--mode", choices=["isolated", "chained"], default="isolated")
    ap.add_argument("--only", default="", help="comma list of golden stems")
    ap.add_argument("--perturb", type=float, default=0.0, help="relative weight noise (negative control)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from tt_gr00t_h import stage_check
    from tt_gr00t_h.host.state_action import Embodiment
    from tt_gr00t_h.reference.action_head import HeadWeights
    from tt_gr00t_h.tt.action_head import TtActionHead
    from tt_gr00t_h.tt.backbone import TtBackbone
    from tt_gr00t_h.tt.device import open_p150, resolve_dispatch
    from tt_gr00t_h.tt.pipeline import TtPolicy
    from tt_gr00t_h.tt.profiles import PROFILES
    from tt_gr00t_h.weights import HEAD, Checkpoint

    prof = PROFILES[a.profile]
    ckpt = Checkpoint(a.data / "GR00T-H-N1.7", perturb=a.perturb)
    emb = Embodiment.load(a.data / "GR00T-H-N1.7", "ucb_dvrk")
    files = sorted(a.goldens.glob("*.pt"))
    if a.only:
        files = [f for f in files if f.stem in a.only.split(",")]
    report = {"profile": a.profile, "mode": a.mode, "perturb": a.perturb, "dispatch": resolve_dispatch(),
              "hardware": "p150a", "tt_metal": "18b718f8", "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open_p150() as mesh:
        t0 = time.time()
        policy = TtPolicy(mesh, TtBackbone(mesh, ckpt, prof),
                          TtActionHead(mesh, HeadWeights(ckpt.prefixed(HEAD), embodiment=emb.projector), prof))
        report["load_s"] = round(time.time() - t0, 1)
        report["observations"] = stage_check.run(policy, emb, files, a.mode, verbose=True)
        policy.close()
    for split in ("gate", "heldout"):
        per = {k: v for k, v in report["observations"].items() if k.startswith(split)}
        if per:
            report[f"worst.{split}"] = stage_check.worst(per)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
