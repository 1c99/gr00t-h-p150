"""Upstream GR00T-H in bf16 (the checkpoint's own dtype and how NVIDIA's policy runs it) on the goldens' inputs and
noise, against the fp32 goldens: the precision yardstick for the device numbers. Same env as make_goldens.py.

    python bf16_yardstick.py --checkpoint <GR00T-H-N1.7> --vlm <Qwen3-VL-2B-Instruct> --goldens <dir> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_goldens import build, fixed_noise  # noqa: E402


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def nrmse(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(((a - b) ** 2).mean().sqrt() / b.std())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vlm", type=Path, required=True)
    ap.add_argument("--goldens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    model, _ = build(a.checkpoint, a.vlm)
    model.to(torch.bfloat16)
    out = {"dtype": "bfloat16", "device": "cpu", "observations": {}}
    for f in sorted(a.goldens.glob("*.pt")):
        g = torch.load(f)
        inputs = {"inputs": {k[len("input."):]: g[k] for k in ("input.input_ids", "input.attention_mask",
                                                                "input.pixel_values", "input.image_grid_thw",
                                                                "input.embodiment_id", "input.state")}}
        with torch.inference_mode(), fixed_noise(g["noise"]):
            act = model.get_action(**inputs)["action_pred"].float()
        ref = g["action.normalized"]
        out["observations"][f.stem] = {"actions": {"pcc": pcc(act, ref), "nrmse": nrmse(act, ref)},
                                       "actions_used": {"pcc": pcc(act[..., :20], ref[..., :20]),
                                                        "nrmse": nrmse(act[..., :20], ref[..., :20])},
                                       "normalized": act[0].tolist()}
        print(f.stem, {k: v for k, v in out["observations"][f.stem].items() if k != "normalized"}, flush=True)
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
