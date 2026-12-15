"""Decoded-action errors of the upstream bf16 run (bf16_yardstick.py output) against the fp32 goldens, with the
package's decoder and the metrics of tt_gr00t_h/e2e.py.

    python code/scripts/bf16_decoded.py --checkpoint <GR00T-H-N1.7> --goldens <dir> --bf16 <json> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tt_gr00t_h.e2e import DECODED_GATED, golden_observation, worst
from tt_gr00t_h.host.state_action import Embodiment
from tt_gr00t_h.metrics import action_errors, compare


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--bf16", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    emb = Embodiment.load(a.checkpoint, "ucb_dvrk")
    src = json.loads(a.bf16.read_text())["observations"]
    res = {}
    for name, row in src.items():
        obs = golden_observation(a.goldens / f"{name}.pt")
        got = np.asarray(row["normalized"], np.float32)
        c = compare(torch.from_numpy(got)[None, :, : emb.action_width], obs["normalized"][..., : emb.action_width])
        r = {"actions_used_pcc": c["pcc"], "actions_used_nrmse": c["nrmse"]}
        for k, v in action_errors(emb.decode(got, obs["state"]), obs["decoded"]).items():
            if k in DECODED_GATED:
                r.update({f"{k.removesuffix('_pose')}_{m}": x for m, x in v.items()})
        res[name] = r
    out = {"source": "upstream GR00T-H in bf16 on the CPU, same inputs and noise, against the fp32 goldens",
           "observations": res}
    for split in ("gate", "heldout"):
        out[f"worst.{split}"] = worst({k: v for k, v in res.items() if k.startswith(split)})
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("worst")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
