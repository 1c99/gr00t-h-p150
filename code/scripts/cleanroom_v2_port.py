"""GR00T-H adapter of cleanroom_v2.py: the end-to-end observations of e2e_device.py, with the metrics of
tt_gr00t_h/e2e.py.

The references run NVIDIA's own GR00T-H code (make_goldens.py: `build`, `fixed_noise`, the steps of
`Gr00tPolicy._get_action`) in its separate Python 3.10 environment with the upstream pins (torch 2.7.1 CPU), so
`refs` runs there and `device` and `score` run in the tt-metal environment. ref_fp32 is the upstream policy in float32;
ref_bf16 is the same policy after `model.to(torch.bfloat16)` with its floating-point inputs cast to bfloat16, its
action chunk cast back to float32. Both decode the chunk with the upstream processor, as the v1 goldens did. The device
is `Gr00tH.__call__` on the p150 with the same frame, raw state, instruction and noise.

The inputs are rebuilt on the reference host by `refs` from the Open-H UCB debridement test episodes (the frame in the
middle of each episode, as make_goldens.py picks it) with the flow-matching noise drawn from the seeded generator, and
saved under eval/cache/v2/inputs/; `device` and `score` read them from there, and the manifest records their sha256."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from tt_gr00t_h._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "gr00t-h-p150"
PROFILES = ("accurate", "fast")
SPLITS = ("gate", "heldout")
GATED = ("actions_used_pcc", "actions_used_nrmse", "psm1_pos_mm_max", "psm1_rot_deg_max", "psm1_gripper_abs_max",
         "psm2_gripper_abs_max")
METRICS = {s: GATED for s in SPLITS}
TORCH_REASON = ("NVIDIA's GR00T-H code pins torch 2.7.1 (with transformers 4.57.3 and diffusers 0.35.1); the "
                "references run it in that environment, everything else in the canonical one")
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("GR00T_H_DATA", Path.home() / "data" / "gr00t-h-p150"))
CHECKPOINT, VLM = DATA / "GR00T-H-N1.7", DATA / "vlm" / "Qwen" / "Qwen3-VL-2B-Instruct"
DATASET = DATA / "open-h" / "Surgical" / "ucberkeley" / "debridement_lerobot"
INPUTS = ROOT / "eval" / "cache" / "v2" / "inputs"
EPISODES = {"gate": (560, 561, 562), "heldout": (563, 564, 565)}
NOISE_SHAPE = (1, 50, 132)  # (1, action_horizon, max_action_dim) of the GR00T-H-N1.7 config
USED_WIDTH = 20  # the ucb_dvrk embodiment's action width
DECODED_GATED = ("psm1_pose", "psm1_gripper", "psm2_gripper")

sys.path.insert(0, str(Path(__file__).resolve().parent))


@dataclass(frozen=True)
class Obs:
    stem: str
    frame: np.ndarray            # (H, W, 3) uint8
    state: dict[str, np.ndarray]  # raw state per group, (D,)
    text: str
    noise: torch.Tensor          # NOISE_SHAPE float32


@dataclass(frozen=True)
class Split:
    name: str
    obs: tuple[Obs, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(o.stem for o in self.obs)

    def describe(self) -> dict:
        return {"n": len(self.obs), "noise_seed": _noise_seed(),
                "observations": [{"stem": o.stem, "text": o.text,
                                  "frame_sha256": hashlib.sha256(o.frame.tobytes()).hexdigest(),
                                  "inputs_sha256": refmanifest.file_sha256(INPUTS / f"{o.stem}.safetensors")}
                                 for o in self.obs]}


def _noise_seed() -> int:
    import make_goldens
    return make_goldens.NOISE_SEED


def _build_inputs() -> None:
    """Every observation's frame, raw state, instruction and noise, as make_goldens.py draws them (one generator over
    the gate then the held-out episodes), written to INPUTS."""
    import pandas as pd

    import make_goldens as mg

    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (DATASET / "meta/tasks.jsonl").open()}
    gen = torch.Generator().manual_seed(mg.NOISE_SEED)
    INPUTS.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for ep in EPISODES[split]:
            df = pd.read_parquet(DATASET / f"data/chunk-000/episode_{ep:06d}.parquet")
            t = len(df) // 2
            row = df.iloc[t]
            frame = mg.decode_frame(DATASET / f"videos/chunk-000/{mg.VIDEO_KEY}/episode_{ep:06d}.mp4", t)
            noise = torch.randn(NOISE_SHAPE, generator=gen, dtype=torch.float32)
            tensors = {"frame": torch.from_numpy(np.ascontiguousarray(frame)), "noise": noise,
                       **{f"state.{k}": torch.from_numpy(v[0, 0].copy()) for k, v in mg.ucb_state(row).items()}}
            stem = f"{split}_{ep:06d}_{t:05d}"
            save_file(tensors, str(INPUTS / f"{stem}.safetensors"),
                      metadata={"text": tasks[int(row["task_index"])], "split": split})


def load_split(split: str) -> Split:
    if not any(INPUTS.glob(f"{split}_*.safetensors")):
        _build_inputs()
    obs = []
    for p in sorted(INPUTS.glob(f"{split}_*.safetensors")):
        from safetensors import safe_open
        with safe_open(str(p), "pt") as f:
            text = f.metadata()["text"]
        t = load_file(str(p))
        state = {k[len("state."):]: v.numpy() for k, v in t.items() if k.startswith("state.")}
        obs.append(Obs(p.stem, t["frame"].numpy(), state, text, t["noise"]))
    return Split(split, tuple(obs))


def _chunk(normalized: torch.Tensor, decoded: dict) -> dict[str, torch.Tensor]:
    out = {"normalized": normalized.float().reshape(1, *normalized.shape[-2:]).contiguous()}
    for k, v in decoded.items():
        a = torch.as_tensor(np.asarray(v, np.float32))
        out[f"decoded.{k}"] = a.reshape(-1, a.shape[-1]).contiguous()
    return out


def _upstream_run(model, processor, o: Obs, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData

    import make_goldens as mg

    tag = EmbodimentTag.resolve(mg.EMBODIMENT)
    states = {k: v[None, None, :] for k, v in o.state.items()}
    step = VLAStepData(images={mg.CAMERA: [o.frame]}, states={k: v[0] for k, v in states.items()}, actions={},
                       text=o.text, embodiment=tag)
    inputs = processor.collator([processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])])
    if dtype == torch.bfloat16:
        batch = inputs["inputs"]
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                batch[k] = v.to(torch.bfloat16)
    with torch.inference_mode(), mg.fixed_noise(o.noise.to(dtype)):
        normalized = model.get_action(**inputs)["action_pred"].float()
    decoded = processor.decode_action(normalized.cpu().numpy(), tag, states)
    return _chunk(normalized, decoded)


def reference(dtype: torch.dtype):
    import make_goldens as mg

    model, processor = mg.build(CHECKPOINT, VLM)
    if dtype == torch.bfloat16:
        model.to(torch.bfloat16)

    def run(s: Split) -> dict[str, torch.Tensor]:
        out = {}
        for k, o in enumerate(s.obs):
            for name, t in _upstream_run(model, processor, o, dtype).items():
                out[f"{k}.{name}"] = t
        return out
    return run


@contextmanager
def device(profile: str):
    from tt_gr00t_h.api import Gr00tH
    from tt_gr00t_h.tt.device import open_p150

    with open_p150() as mesh:
        policy = Gr00tH.from_pretrained(backend="tt", profile=profile, device=mesh)

        def run(s: Split) -> dict[str, torch.Tensor]:
            out = {}
            for k, o in enumerate(s.obs):
                chunk = policy({"camera_left": o.frame}, o.state, o.text, noise=o.noise)
                for name, t in _chunk(torch.from_numpy(chunk.normalized), chunk.actions).items():
                    out[f"{k}.{name}"] = t
            return out
        try:
            yield run
        finally:
            policy.close()


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """tt_gr00t_h/e2e.py `score` of every observation against ref_fp32, and the split's worst observation (`worst`)."""
    from tt_gr00t_h.metrics import action_errors, compare

    per = []
    for k in range(len(s.obs)):
        c = compare(out[f"{k}.normalized"][..., :USED_WIDTH], ref[f"{k}.normalized"][..., :USED_WIDTH])
        r = {"actions_used_pcc": c["pcc"], "actions_used_nrmse": c["nrmse"]}
        dec = lambda d: {g: d[f"{k}.decoded.{g}"].numpy() for g in DECODED_GATED}  # noqa: E731
        for g, v in action_errors(dec(out), dec(ref)).items():
            r.update({f"{g.removesuffix('_pose')}_{m}": x for m, x in v.items()})
        per.append(r)
    return {m: (min if m.endswith("_pcc") else max)(r[m] for r in per) for m in GATED}


def synthetic_split(split: str) -> Split:
    z = np.zeros(1, np.float32)
    return Split(split, (Obs("x", np.zeros((2, 2, 3), np.uint8), {"g": z}, "", torch.zeros(NOISE_SHAPE)),))


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    pose = torch.cat([torch.rand(50, 3, generator=g), torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(50, 4)], 1)
    return {"0.normalized": torch.randn(1, 50, 132, generator=g), "0.decoded.psm1_pose": pose,
            "0.decoded.psm1_gripper": torch.rand(50, 1, generator=g), "0.decoded.psm2_gripper": torch.rand(50, 1, generator=g)}
