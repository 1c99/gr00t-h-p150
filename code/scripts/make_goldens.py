"""fp32 CPU goldens from NVIDIA's own GR00T-H code (github.com/NVIDIA-Medtech/GR00T-H) for Open-H observations.

Runs in a separate Python 3.10 env with the upstream pins (torch 2.7.1 CPU, transformers 4.57.3, diffusers 0.35.1)
and the GR00T-H repo installed (`pip install --no-deps -e <GR00T-H>`). It is not a runtime dependency of the package.

    ATEN_CPU_CAPABILITY=avx2 python make_goldens.py --checkpoint <GR00T-H-N1.7 dir> --vlm <Qwen3-VL-2B-Instruct dir> \
        --dataset <open-h>/Surgical/ucberkeley/debridement_lerobot --out <dir> \
        --split gate:0,1,2,3,4,5 --split heldout:300,301,302,303,304,305

The checkpoint's config names nvidia/Cosmos-Reason2-2B as the VLM, a gated repo. Every backbone weight is in the
GR00T-H checkpoint itself; the VLM repo only supplies the Qwen3-VL config, tokenizer and image processor, so
--vlm points at Qwen/Qwen3-VL-2B-Instruct (Apache-2.0), the base Cosmos-Reason2-2B was trained from. The script
asserts that loading the checkpoint leaves no backbone parameter at its Qwen3-VL value.

The references run on the AVX2 ATen kernels on every x86 host. In torch 2.7.1 those give the uint8 antialiased
resize the same pixels as the package's host preprocessing (tt_gr00t_h/host/processor.py); the default AVX-512
kernels put about 8% of the pixel values one level off. The script refuses any other kernels, and so runs on x86
hosts only. The MKL branch and the oneDNN ISA still move the fp32 bits past the pixels from host to host; the
manifest records them (host_math).

Per observation it writes <split>_<episode>_<frame>.pt (fp32 tensors) with the frame PNG, and manifest.json with
versions and sha256 of every file. The flow-matching noise is drawn from a seeded generator and stored, and the
official `get_action` is run with torch.randn patched to return it, so a device run can use the same noise.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

EMBODIMENT = "ucb_dvrk"
CAMERA = "camera_left"
VIDEO_KEY = "observation.images.left"
NOISE_SEED = 20261204
REFERENCE_CPU_KERNELS = "AVX2"
# Settings that change fp32 reference bits beyond the pixels (MKL branch, oneDNN ISA); recorded, not pinned.
HOST_MATH_ENV = ("ATEN_CPU_CAPABILITY", "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA",
                 "OMP_NUM_THREADS")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_frame(video: Path, index: int) -> np.ndarray:
    import av

    with av.open(str(video)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i == index:
                return frame.to_ndarray(format="rgb24")
    raise IndexError(f"{video}: frame {index} past the end")


def ucb_state(row: pd.Series) -> dict[str, np.ndarray]:
    cart = np.asarray(row["observation.cartesian_state"], np.float32)
    joints = np.asarray(row["observation.state"], np.float32)
    s = {"psm1_pose": cart[0:7], "psm1_gripper": cart[7:8], "psm2_pose": cart[8:15], "psm2_gripper": cart[15:16],
         "psm1_joints": joints[0:7], "psm2_joints": joints[7:14]}
    return {k: v[None, None, :] for k, v in s.items()}


class Recorder:
    """Forward hooks on the official modules; every captured tensor is detached to fp32 CPU."""

    def __init__(self, model):
        self.data: dict[str, torch.Tensor] = {}
        self.dit_calls = 0
        self.handles = []
        bb, ah = model.backbone.model, model.action_head
        self.handles.append(bb.model.visual.register_forward_hook(self.on_visual))
        self.handles.append(bb.model.language_model.register_forward_pre_hook(self.on_lm_in, with_kwargs=True))
        self.handles.append(bb.model.language_model.register_forward_hook(self.on_lm_out))
        self.handles.append(ah.vlln.register_forward_hook(self.put("action_head.vlln")))
        self.handles.append(ah.state_encoder.register_forward_hook(self.put("action_head.state_features")))
        self.handles.append(ah.model.register_forward_pre_hook(self.on_dit_in, with_kwargs=True))
        self.handles.append(ah.model.register_forward_hook(self.on_dit_out))
        self.handles.append(ah.action_decoder.register_forward_hook(self.on_decoder))
        for i, blk in enumerate(ah.model.transformer_blocks):
            self.handles.append(blk.register_forward_hook(self.on_block(i)))
        for i, blk in enumerate(bb.model.visual.blocks):
            if i in (0, 5, 11, 17, len(bb.model.visual.blocks) - 1):
                self.handles.append(blk.register_forward_hook(self.put(f"vision.block{i:02d}")))
        for i, layer in enumerate(bb.model.language_model.layers):
            self.handles.append(layer.register_forward_hook(self.on_layer(i)))

    @staticmethod
    def f(t):
        return t.detach().float().cpu().clone()

    def put(self, key):
        def hook(_m, _i, out):
            self.data[key] = self.f(out[0] if isinstance(out, tuple) else out)
        return hook

    def on_visual(self, _m, _i, out):
        embeds, deepstack = out
        self.data["vision.embeds"] = self.f(embeds)
        for j, d in enumerate(deepstack):
            self.data[f"vision.deepstack{j}"] = self.f(d)

    def on_lm_in(self, _m, args, kwargs):
        for k in ("inputs_embeds", "position_ids", "attention_mask", "visual_pos_masks"):
            v = kwargs.get(k)
            if isinstance(v, torch.Tensor):
                self.data[f"llm.in.{k}"] = v.detach().cpu().clone() if not v.is_floating_point() else self.f(v)

    def on_lm_out(self, _m, _i, out):
        self.data["llm.last_hidden_state"] = self.f(out.last_hidden_state)

    def on_layer(self, i):
        def hook(_m, _i, out):
            self.data[f"llm.layer{i:02d}"] = self.f(out[0] if isinstance(out, tuple) else out)
        return hook

    def on_dit_in(self, _m, args, kwargs):
        s = self.dit_calls
        self.data[f"dit.step{s}.sa_embs"] = self.f(kwargs["hidden_states"])
        self.data[f"dit.step{s}.timestep"] = kwargs["timestep"].detach().cpu().clone()
        if s == 0:
            self.data["dit.image_mask"] = kwargs["image_mask"].detach().cpu().clone()
            self.data["dit.backbone_attention_mask"] = kwargs["backbone_attention_mask"].detach().cpu().clone()

    def on_dit_out(self, _m, _i, out):
        self.data[f"dit.step{self.dit_calls}.out"] = self.f(out)
        self.dit_calls += 1

    def on_decoder(self, _m, _i, out):
        self.data[f"dit.step{self.dit_calls - 1}.decoded"] = self.f(out)

    def on_block(self, i):
        def hook(_m, _i, out):
            if self.dit_calls == 0:
                self.data[f"dit.step0.block{i:02d}"] = self.f(out)
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def build(checkpoint: Path, vlm: Path):
    import gr00t.model  # noqa: F401  (registers Gr00tN1d7 with AutoModel / AutoProcessor)
    from safetensors import safe_open
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(str(checkpoint), model_name=str(vlm))
    model.eval().to(torch.float32)
    # Every backbone tensor must come from the GR00T-H checkpoint, never from the VLM repo.
    ckpt = {}
    for shard in sorted(checkpoint.glob("model-*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for k in f.keys():
                ckpt[k] = shard
    state = model.state_dict()
    missing = [k for k in state if k not in ckpt and not k.startswith("action_head.dropout_prob")]
    if [k for k in missing if k != "backbone.model.lm_head.weight"]:
        raise SystemExit(f"parameters not in the checkpoint: {missing[:8]}")
    with safe_open(str(sorted(checkpoint.glob('model-*.safetensors'))[0]), "pt") as f:
        probe = "backbone.model.model.visual.blocks.0.attn.qkv.weight"
        src = ckpt[probe]
    with safe_open(str(src), "pt") as f:
        assert torch.equal(f.get_tensor(probe).float(), state[probe].float()), "checkpoint not loaded into backbone"

    processor = AutoProcessor.from_pretrained(str(checkpoint), model_name=str(vlm))
    processor.eval()
    return model, processor


@contextlib.contextmanager
def fixed_noise(noise: torch.Tensor):
    real = torch.randn

    def randn(*args, **kwargs):
        size = kwargs.get("size", args[0] if args else None)
        if tuple(size) != tuple(noise.shape):
            return real(*args, **kwargs)
        return noise.clone().to(kwargs.get("dtype") or noise.dtype)

    torch.randn = randn
    try:
        yield
    finally:
        torch.randn = real


def run_one(model, processor, frame: np.ndarray, state: dict, text: str, noise: torch.Tensor) -> dict:
    """The steps of gr00t.policy.Gr00tPolicy._get_action, with fp32 instead of bf16 and the noise fixed."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData

    tag = EmbodimentTag.resolve(EMBODIMENT)
    step = VLAStepData(images={CAMERA: [frame]}, states={k: v[0] for k, v in state.items()}, actions={}, text=text,
                       embodiment=tag)
    processed = processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
    inputs = processor.collator([processed])
    rec = Recorder(model)
    try:
        with torch.inference_mode(), fixed_noise(noise):
            pred = model.get_action(**inputs)
    finally:
        rec.close()
    normalized = pred["action_pred"].float()
    states = {k: v for k, v in state.items()}
    decoded = processor.decode_action(normalized.cpu().numpy(), tag, states)
    out = dict(rec.data)
    batch = inputs["inputs"]
    for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "embodiment_id", "state"):
        v = batch[k]
        out[f"input.{k}"] = v.detach().cpu().clone() if not v.is_floating_point() else v.detach().float().cpu().clone()
    out["noise"] = noise.clone()
    out["action.normalized"] = normalized.cpu().clone()
    for k, v in decoded.items():
        out[f"action.decoded.{k}"] = torch.from_numpy(np.asarray(v, np.float32))
    for k, v in state.items():
        out[f"input.raw_state.{k}"] = torch.from_numpy(v)
    out["input.text"] = text
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vlm", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", action="append", required=True, help="name:ep,ep,...")
    ap.add_argument("--frame", type=int, default=-1, help="frame index; -1 = the middle of the episode")
    a = ap.parse_args()

    kernels = torch.backends.cpu.get_cpu_capability()
    if kernels != REFERENCE_CPU_KERNELS:
        raise SystemExit(f"ATen CPU kernels {kernels}: run with ATEN_CPU_CAPABILITY=avx2 so the upstream resize gives "
                         "the package's camera pixels")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, processor = build(a.checkpoint, a.vlm)
    a.out.mkdir(parents=True, exist_ok=True)
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (a.dataset / "meta/tasks.jsonl").open()}
    gen = torch.Generator().manual_seed(NOISE_SEED)
    cfg = model.config
    manifest = {"embodiment": EMBODIMENT, "camera": CAMERA, "noise_seed": NOISE_SEED, "files": {},
                "observations": [],
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "transformers": __import__("transformers").__version__,
                             "diffusers": __import__("diffusers").__version__, "numpy": np.__version__},
                "dtype": "float32", "device": "cpu", "cpu_kernels": kernels, "argv": sys.argv[1:],
                "host_math": {"machine": platform.machine(), "threads": torch.get_num_threads(),
                              "env": {k: os.environ.get(k) for k in HOST_MATH_ENV},
                              "mkl": torch.backends.mkl.is_available(), "mkldnn": torch.backends.mkldnn.is_available()}}
    for spec in a.split:
        name, eps = spec.split(":")
        for ep in [int(e) for e in eps.split(",")]:
            df = pd.read_parquet(a.dataset / f"data/chunk-000/episode_{ep:06d}.parquet")
            t = len(df) // 2 if a.frame < 0 else a.frame
            row = df.iloc[t]
            frame = decode_frame(a.dataset / f"videos/chunk-000/{VIDEO_KEY}/episode_{ep:06d}.mp4", t)
            text = tasks[int(row["task_index"])]
            noise = torch.randn((1, cfg.action_horizon, cfg.max_action_dim), generator=gen, dtype=torch.float32)
            out = run_one(model, processor, frame, ucb_state(row), text, noise)
            stem = f"{name}_{ep:06d}_{t:05d}"
            png = a.out / f"{stem}.png"
            Image.fromarray(frame).save(png)
            pt = a.out / f"{stem}.pt"
            torch.save(out, pt)
            manifest["observations"].append({"split": name, "episode": ep, "frame": t, "stem": stem, "task": text,
                                             "image_hw": list(frame.shape[:2]),
                                             "seq_len": int(out["input.input_ids"].shape[1]),
                                             "pixel_rows": int(out["input.pixel_values"].shape[0]),
                                             "grid_thw": out["input.image_grid_thw"].tolist()})
            print(stem, "seq", out["input.input_ids"].shape, "pix", out["input.pixel_values"].shape,
                  "act", out["action.normalized"].shape, flush=True)
    for p in sorted(a.out.glob("*")):
        if p.name != "manifest.json":
            manifest["files"][p.name] = sha256(p)
    for p in sorted(a.checkpoint.glob("*.json")) + sorted(a.checkpoint.glob("*.safetensors")):
        manifest.setdefault("checkpoint_sha256", {})[p.name] = sha256(p)
    for p in sorted(a.vlm.glob("*.json")) + [a.vlm / "merges.txt"]:
        manifest.setdefault("vlm_sha256", {})[p.name] = sha256(p)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
