"""Observation -> model inputs, the eval path of GR00T-H's Gr00tN1d7Processor (gr00t/model/gr00t_n1d7/
processing_gr00t_n1d7.py and image_augmentations.py; Apache-2.0):

  camera frames  ResizeWithPadding to image_target_size, CenterCrop to image_crop_size, then the Qwen3-VL processor
                 (smart resize to multiples of 32, normalise, 16x16x2 patches) inside the Qwen chat template
  instruction    lower-cased, punctuation removed (formalize_language)
  state          normalised per embodiment (host/state_action.py), zero padded to 132; ucb_dvrk zeroes it later
"""

from __future__ import annotations

import json
import platform
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tt_gr00t_h.arch import GR00T_H, Arch
from tt_gr00t_h.host.state_action import Embodiment


@dataclass
class ModelInputs:
    input_ids: torch.Tensor  # (1, S) int64
    attention_mask: torch.Tensor  # (1, S) int64
    pixel_values: torch.Tensor  # (P, 1536) fp32 patches
    image_grid_thw: torch.Tensor  # (V, 3) int64
    state: torch.Tensor  # (1, 1, 132) fp32
    embodiment_id: int

    @property
    def image_mask(self) -> torch.Tensor:
        return self.input_ids == GR00T_H.text.image_token_id


# x86 ATen kernels whose uint8 antialiased resize gives the canonical camera pixels (equal to each other:
# test_cpu_kernels_host.py). The fp32 references use the upstream pins (torch 2.7.1), where only AVX2 gives those
# pixels, so code/scripts/make_goldens.py runs at AVX2.
CANONICAL_X86_KERNELS = ("AVX2", "AVX512")


def check_cpu_kernels(machine: str | None = None, capability: str | None = None) -> None:
    """Refuse x86 ATen kernels whose resize rounds camera pixels differently from the canonical ones."""
    machine = platform.machine() if machine is None else machine
    capability = torch.backends.cpu.get_cpu_capability() if capability is None else capability
    if machine in ("x86_64", "AMD64") and capability not in CANONICAL_X86_KERNELS:
        raise RuntimeError(f"ATen CPU kernels {capability} give other camera pixels than {CANONICAL_X86_KERNELS}; "
                           "unset ATEN_CPU_CAPABILITY or set it to avx2")


def resize_with_padding(img: torch.Tensor, target: tuple[int, int]) -> torch.Tensor:
    """(C, H, W) uint8 -> (C, th, tw): aspect-preserving antialiased resize, then centred black bars."""
    import torchvision.transforms.v2.functional as TF

    th, tw = target
    _, h, w = img.shape
    scale = min(th / h, tw / w)
    nh, nw = int(h * scale), int(w * scale)
    out = TF.resize(img[None], [nh, nw], antialias=True)
    ph, pw = th - nh, tw - nw
    return TF.pad(out, padding=[pw // 2, ph // 2, pw - pw // 2, ph - ph // 2], fill=0)[0]


def center_crop(img: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    import torchvision.transforms.v2.functional as TF

    return TF.center_crop(img, list(size))


class Processor:
    def __init__(self, checkpoint: str | Path, qwen_dir: str | Path, embodiment: str, arch: Arch = GR00T_H):
        from transformers import AutoProcessor

        check_cpu_kernels()
        self.arch = arch
        cfg = json.loads((Path(checkpoint) / "processor_config.json").read_text())["processor_kwargs"]
        if cfg.get("letter_box_transform") or cfg.get("use_albumentations") or cfg.get("exclude_state"):
            raise NotImplementedError("letter-box, albumentations and exclude_state eval transforms are not ported")
        self.target = tuple(cfg["image_target_size"])
        self.crop = tuple(cfg["image_crop_size"])
        self.emb = Embodiment.load(checkpoint, embodiment)
        self.qwen = AutoProcessor.from_pretrained(str(qwen_dir))
        self.qwen.tokenizer.padding_side = "left"

    def language(self, text: str) -> str:
        return re.sub(r"[^\w\s]", "", text.lower()) if self.emb.formalize_language else text

    def image(self, frame: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 RGB -> (crop_h, crop_w, 3) uint8, the eval image transform."""
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"camera frame must be (H, W, 3) uint8 RGB, got {frame.dtype} {frame.shape}")
        t = torch.from_numpy(np.array(frame)).permute(2, 0, 1)
        t = center_crop(resize_with_padding(t, self.target), self.crop)
        return t.permute(1, 2, 0).contiguous().numpy()

    def __call__(self, frames: dict[str, np.ndarray], state: dict[str, np.ndarray], instruction: str) -> ModelInputs:
        from PIL import Image

        missing = [c for c in self.emb.cameras if c not in frames]
        if missing:
            raise KeyError(f"{self.emb.tag} needs camera frames {list(self.emb.cameras)}; missing {missing}")
        missing = [k for k in self.emb.state_inputs() if k not in state]
        if missing:
            raise KeyError(f"{self.emb.tag} needs state keys {list(self.emb.state_inputs())}; missing {missing}")
        images = [Image.fromarray(self.image(frames[c])) for c in self.emb.cameras]
        conversation = [{"role": "user", "content": [*[{"type": "image", "image": im} for im in images],
                                                     {"type": "text", "text": self.language(instruction)}]}]
        text = self.qwen.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        enc = self.qwen(text=[text], images=images, return_tensors="pt", padding=True)
        st = self.emb.normalize_state(state, self.arch.head.state_dim)
        return ModelInputs(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                           pixel_values=enc["pixel_values"].float(), image_grid_thw=enc["image_grid_thw"],
                           state=torch.from_numpy(st)[None, None], embodiment_id=self.emb.projector)
