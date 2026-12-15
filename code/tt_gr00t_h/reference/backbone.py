"""fp32 CPU reference of the GR00T-H backbone: transformers' Qwen3-VL (vision tower with deepstack mergers, and the
first 16 text decoder layers), with every weight from the GR00T-H checkpoint.

GR00T's Qwen3Backbone pops decoder layers 16..27 and returns `hidden_states[-1]` of a Qwen3-VL forward. Under the
upstream pin (transformers 4.57.3) that is the raw output of decoder layer 15, before the final RMSNorm: the action
head's LayerNorm of it reproduces the golden `action_head.vlln` to 4e-8, and of the normed output only to 0.77
(dev/ref_check.py). The final norm is therefore replaced by the identity here, and the device never runs it.
"""

from __future__ import annotations

from pathlib import Path

import torch

from tt_gr00t_h.arch import GR00T_H, Arch
from tt_gr00t_h.weights import BACKBONE, Checkpoint


def build_backbone(ckpt: Checkpoint, qwen_dir: str | Path, arch: Arch = GR00T_H) -> torch.nn.Module:
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    cfg = AutoConfig.from_pretrained(str(qwen_dir))
    cfg.text_config.num_hidden_layers = arch.text.layers
    for c in (cfg, cfg.text_config, cfg.vision_config):
        c._attn_implementation = "sdpa"
    model = Qwen3VLModel(cfg).float().eval()
    sd = {k: v for k, v in ckpt.prefixed(BACKBONE).items() if k != "language_model.norm.weight"}
    model.language_model.norm = torch.nn.Identity()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"backbone weights: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model


class Capture:
    """Forward hooks for per-stage tensors of the reference backbone."""

    def __init__(self, model: torch.nn.Module):
        self.data: dict[str, torch.Tensor] = {}
        self.handles = [model.visual.register_forward_hook(self._visual)]
        for i, layer in enumerate(model.language_model.layers):
            self.handles.append(layer.register_forward_hook(self._layer(i)))

    def _visual(self, _m, _i, out):
        embeds = out.pooler_output if hasattr(out, "pooler_output") else out[0]
        deep = out.deepstack_features if hasattr(out, "deepstack_features") else out[1]
        self.data["vision.embeds"] = embeds.detach().float()
        for j, d in enumerate(deep):
            self.data[f"vision.deepstack{j}"] = d.detach().float()

    def _layer(self, i):
        def hook(_m, _i, out):
            self.data[f"llm.layer{i:02d}"] = (out[0] if isinstance(out, tuple) else out).detach().float()
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def run_backbone(model, input_ids, attention_mask, pixel_values, image_grid_thw, stages: dict | None = None):
    """(B, S, 2048) hidden states of decoder layer 15, before the (dropped) final norm."""
    cap = Capture(model) if stages is not None else None
    try:
        mm = (input_ids == model.config.image_token_id).long()  # 1 marks image rows for M-RoPE
        out = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values.float(),
                    image_grid_thw=image_grid_thw, mm_token_type_ids=mm, use_cache=False)
    finally:
        if cap is not None:
            cap.close()
            stages.update(cap.data)
    return out.last_hidden_state.float()
