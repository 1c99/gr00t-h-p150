"""Read-on-demand view of the sharded GR00T-H-N1.7 safetensors checkpoint (6.5 GB, bf16 tensors)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

BACKBONE = "backbone.model.model."
VISION = BACKBONE + "visual."
TEXT = BACKBONE + "language_model."
HEAD = "action_head."


class Checkpoint:
    """perturb > 0 adds Gaussian noise of perturb x the tensor's own std (seed 1234) to every tensor with at least 2
    dimensions and 4096 elements (matmul, convolution and embedding weights; not norms or biases), the weight-noise
    negative control of the device gates."""

    def __init__(self, directory: str | Path, perturb: float = 0.0):
        from safetensors import safe_open

        self.dir, self.perturb = Path(directory), perturb
        index = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._files = {name: safe_open(str(self.dir / name), framework="pt") for name in sorted(set(index.values()))}
        self._where = index

    def keys(self):
        return self._where.keys()

    def __contains__(self, name: str) -> bool:
        return name in self._where

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._files[self._where[name]].get_tensor(name)

    def get(self, name: str) -> torch.Tensor:
        """The tensor as fp32."""
        return self[name].float()

    def prefixed(self, prefix: str) -> dict[str, torch.Tensor]:
        """Every tensor under `prefix`, with the prefix stripped, as fp32."""
        out = {k[len(prefix):]: self.get(k) for k in sorted(self._where) if k.startswith(prefix)}
        if self.perturb:
            gen = torch.Generator().manual_seed(1234)
            for k, v in out.items():
                if v.dim() >= 2 and v.numel() >= 4096:
                    out[k] = v + self.perturb * v.std() * torch.randn(v.shape, generator=gen)
        return out


def resolve_dirs(weights_dir: str | Path | None = None, qwen_dir: str | Path | None = None) -> tuple[Path, Path]:
    """The GR00T-H checkpoint and the Qwen3-VL config/tokenizer directories: arguments, then $GR00T_H_WEIGHTS_DIR and
    $GR00T_H_QWEN_DIR, then the Hub at the pinned revisions (only the files the package reads)."""
    import os

    from tt_gr00t_h.arch import (GR00T_H_FILES, GR00T_H_REPO, GR00T_H_REVISION, QWEN_VL_FILES, QWEN_VL_REPO,
                                 QWEN_VL_REVISION)

    weights_dir = weights_dir or os.environ.get("GR00T_H_WEIGHTS_DIR")
    qwen_dir = qwen_dir or os.environ.get("GR00T_H_QWEN_DIR")
    if not weights_dir or not qwen_dir:
        from huggingface_hub import snapshot_download

        if not weights_dir:
            weights_dir = snapshot_download(GR00T_H_REPO, revision=GR00T_H_REVISION, allow_patterns=list(GR00T_H_FILES))
        if not qwen_dir:
            qwen_dir = snapshot_download(QWEN_VL_REPO, revision=QWEN_VL_REVISION, allow_patterns=list(QWEN_VL_FILES))
    return Path(weights_dir), Path(qwen_dir)
