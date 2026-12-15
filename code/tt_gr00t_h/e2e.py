"""End-to-end scoring of a policy against the upstream fp32 goldens, through the production path: the golden camera
frame, raw state and instruction go into `Gr00tH.__call__` with the golden noise, and the action chunk comes back.

Metrics per observation:
  actions_used_pcc / _nrmse   normalised action chunk, the embodiment's 20 used dims (50 x 20)
  psm1_pos_mm_max             decoded absolute PSM1 pose: worst position error over the chunk, mm
  psm1_rot_deg_max            decoded absolute PSM1 pose: worst orientation error, degrees
  psm{1,2}_gripper_abs_max    decoded gripper: worst absolute error
A split's metric is its worst observation. ucb_dvrk's PSM2 arm is idle in the training data (its action statistics
have std 0), so its decoded pose is the model's raw normalised output added to the reference pose; only PSM1 and the
grippers carry physical units, and the PSM2 pose is scored on the normalised chunk only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tt_gr00t_h.metrics import action_errors, compare

DECODED_GATED = ("psm1_pose", "psm1_gripper", "psm2_gripper")


def golden_observation(path: Path) -> dict:
    g = torch.load(path)
    frame = np.array(Image.open(path.with_suffix(".png")).convert("RGB"))
    state = {k[len("input.raw_state."):]: v[0, 0].numpy() for k, v in g.items() if k.startswith("input.raw_state.")}
    return {"name": path.stem, "frames": {"camera_left": frame}, "state": state, "instruction": g["input.text"],
            "noise": g["noise"], "normalized": g["action.normalized"],
            "decoded": {k[len("action.decoded."):]: v[0].numpy() for k, v in g.items() if k.startswith("action.decoded.")}}


def score(policy, obs: dict, noise: torch.Tensor | None = None, frames: dict | None = None) -> dict:
    chunk = policy(frames or obs["frames"], obs["state"], obs["instruction"], noise=obs["noise"] if noise is None else noise)
    width = policy.processor.emb.action_width
    got = torch.from_numpy(chunk.normalized)[None]
    c = compare(got[..., :width], obs["normalized"][..., :width])
    out = {"actions_used_pcc": c["pcc"], "actions_used_nrmse": c["nrmse"],
           "actions_all_pcc": compare(got, obs["normalized"])["pcc"]}
    for k, v in action_errors(chunk.actions, obs["decoded"]).items():
        if k in DECODED_GATED:
            out.update({f"{k.removesuffix('_pose')}_{m}": x for m, x in v.items()})
    return out


MIN_METRICS = ("actions_used_pcc",)


def worst(per_obs: dict[str, dict]) -> dict:
    keys = next(iter(per_obs.values())).keys()
    return {k: (min if k in MIN_METRICS or k.endswith("_pcc") else max)(o[k] for o in per_obs.values()) for k in keys}


def run_split(policy, goldens: Path, split: str) -> dict:
    per = {p.stem: score(policy, golden_observation(p)) for p in sorted(goldens.glob(f"{split}_*.pt"))}
    if not per:
        raise FileNotFoundError(f"no {split}_*.pt goldens in {goldens}")
    return {"split": split, "observations": per, "worst": worst(per)}


def negative_controls(policy, goldens: Path) -> dict:
    """Wrong inputs that a working gate must reject: another observation's noise, and another observation's image."""
    files = sorted(goldens.glob("gate_*.pt"))
    a, b = golden_observation(files[0]), golden_observation(files[1])
    return {"wrong_noise": score(policy, a, noise=b["noise"]), "wrong_image": score(policy, a, frames=b["frames"])}
