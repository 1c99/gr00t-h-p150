"""Python API: one observation in, one 50-step action chunk out, from the fp32 CPU reference (`cpu_fp32`) or the
TTNN port on one p150 (`tt`).

    from tt_gr00t_h import Gr00tH
    policy = Gr00tH.from_pretrained(backend="tt", profile="accurate")   # opens the p150 unless device= is given
    chunk = policy({"camera_left": frame}, state, "surgical_debridement", seed=0)
    chunk.actions["psm1_pose"]              # (50, 7) absolute xyz + quaternion (xyzw)
    policy.close()                          # frees the device buffers and closes a device it opened
"""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from tt_gr00t_h.arch import GR00T_H
from tt_gr00t_h.host.processor import ModelInputs, Processor
from tt_gr00t_h.weights import HEAD, Checkpoint, resolve_dirs

BACKENDS = ("tt", "cpu_fp32")
DEFAULT_EMBODIMENT = "ucb_dvrk"


@dataclass
class ActionChunk:
    actions: dict[str, np.ndarray]  # absolute actions per group, (horizon, D)
    normalized: np.ndarray  # (horizon, 132) model output before decoding
    seed: int | None
    timing_ms: dict[str, float] = field(default_factory=dict)


class Gr00tH:
    DEFAULT_PROFILE = "accurate"

    def __init__(self, backend: str, profile: str, embodiment: str, weights_dir, qwen_dir, device=None,
                 traced: bool = False, perturb: float = 0.0):
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
        from tt_gr00t_h.reference.action_head import HeadWeights

        self.backend, self.profile, self.embodiment = backend, profile, embodiment
        self.processor = Processor(weights_dir, qwen_dir, embodiment)
        ckpt = Checkpoint(weights_dir, perturb=perturb)  # perturb: negative-control hook of the device tests
        head = HeadWeights(ckpt.prefixed(HEAD), embodiment=self.processor.emb.projector)
        if backend == "cpu_fp32":
            from tt_gr00t_h.reference.backbone import build_backbone

            self._head, self._backbone = head, build_backbone(ckpt, qwen_dir)
        else:
            from tt_gr00t_h.tt.action_head import TtActionHead
            from tt_gr00t_h.tt.backbone import TtBackbone
            from tt_gr00t_h.tt.device import open_p150
            from tt_gr00t_h.tt.pipeline import TRACE_REGION_SIZE, TtPolicy
            from tt_gr00t_h.tt.profiles import PROFILES

            with contextlib.ExitStack() as stack:
                if device is None:
                    device = stack.enter_context(open_p150(trace_region_size=TRACE_REGION_SIZE if traced else 0))
                self._tt = TtPolicy(device, TtBackbone(device, ckpt, PROFILES[profile]),
                                    TtActionHead(device, head, PROFILES[profile]), traced=traced)
                self._own_device = stack.pop_all()
            self.device = device

    @classmethod
    def from_pretrained(cls, backend: str | None = None, profile: str | None = None, embodiment: str | None = None,
                        weights_dir=None, qwen_dir=None, device=None, traced: bool | None = None,
                        perturb: float = 0.0) -> "Gr00tH":
        backend = backend or os.environ.get("GR00T_H_BACKEND", "tt")
        profile = profile or os.environ.get("GR00T_H_PROFILE", cls.DEFAULT_PROFILE)
        embodiment = embodiment or os.environ.get("GR00T_H_EMBODIMENT", DEFAULT_EMBODIMENT)
        if traced is None:
            traced = os.environ.get("GR00T_H_TRACE", "0") == "1"
        w, q = resolve_dirs(weights_dir, qwen_dir)
        return cls(backend, profile, embodiment, w, q, device, traced, perturb)

    @staticmethod
    def noise(seed: int | None) -> tuple[torch.Tensor, int]:
        """The flow-matching start: standard normal (1, 50, 132), from a seeded CPU generator."""
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")
        h = GR00T_H.head
        gen = torch.Generator().manual_seed(int(seed))
        return torch.randn((1, h.horizon, h.action_dim), generator=gen, dtype=torch.float32), int(seed)

    @torch.no_grad()
    def sample(self, inputs: ModelInputs, noise: torch.Tensor) -> torch.Tensor:
        """Model inputs + noise -> (1, 50, 132) normalised actions."""
        if self.backend == "cpu_fp32":
            from tt_gr00t_h.reference import action_head as AH
            from tt_gr00t_h.reference.backbone import run_backbone

            hs = run_backbone(self._backbone, inputs.input_ids, inputs.attention_mask, inputs.pixel_values,
                              inputs.image_grid_thw)
            return AH.sample(self._head, hs, inputs.image_mask, inputs.attention_mask.bool(), inputs.state, noise)
        return self._tt(inputs, noise)

    def close(self):
        if getattr(self, "_tt", None) is not None:
            self._tt.close()
            self._tt = None
        if getattr(self, "_own_device", None) is not None:
            self._own_device.close()
            self._own_device = None

    def __call__(self, frames: dict[str, np.ndarray], state: dict[str, np.ndarray], instruction: str,
                 seed: int | None = None, noise: torch.Tensor | None = None) -> ActionChunk:
        t0 = time.perf_counter()
        inputs = self.processor(frames, state, instruction)
        if noise is None:
            noise, seed = self.noise(seed)
        t1 = time.perf_counter()
        normalized = self.sample(inputs, noise.float())
        t2 = time.perf_counter()
        if not torch.isfinite(normalized).all():
            raise FloatingPointError("non-finite action chunk")
        arr = normalized[0].numpy()
        actions = self.processor.emb.decode(arr, state)
        t3 = time.perf_counter()
        return ActionChunk(actions=actions, normalized=arr, seed=seed,
                           timing_ms={"preprocess": 1e3 * (t1 - t0), "model": 1e3 * (t2 - t1),
                                      "decode": 1e3 * (t3 - t2)})
