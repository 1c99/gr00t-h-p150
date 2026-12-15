"""Architecture constants of GR00T-H-N1.7, read from the checkpoint's config.json (Gr00tN1d7) and the Qwen3-VL-2B
config that the backbone is built from. One frozen dataclass; every other module reads sizes from here."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

GR00T_H_REPO, GR00T_H_REVISION = "nvidia/GR00T-H-N1.7", "04938f866d67568a28a7ea429216b325768ba834"
# The checkpoint names nvidia/Cosmos-Reason2-2B as its VLM, a gated repo this package cannot read. Every backbone
# weight is in the GR00T-H checkpoint; the VLM repo only supplies the Qwen3-VL config, tokenizer and image
# processor, so they come from Qwen/Qwen3-VL-2B-Instruct (Apache-2.0), the model Cosmos-Reason2-2B is trained from.
QWEN_VL_REPO, QWEN_VL_REVISION = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"
QWEN_VL_FILES = ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "chat_template.json")
GR00T_H_FILES = ("config.json", "embodiment_id.json", "processor_config.json", "statistics.json",
                 "model.safetensors.index.json", "model-00001-of-00002.safetensors",
                 "model-00002-of-00002.safetensors")


@dataclass(frozen=True)
class VisionArch:
    depth: int = 24
    dim: int = 1024
    heads: int = 16
    mlp: int = 4096
    out_dim: int = 2048
    patch: int = 16
    temporal_patch: int = 2
    merge: int = 2
    num_pos: int = 2304
    deepstack: tuple[int, ...] = (5, 11, 17)
    eps: float = 1e-6


@dataclass(frozen=True)
class TextArch:
    layers: int = 16  # GR00T keeps the first select_layer=16 of Qwen3-VL-2B's 28 decoder layers
    dim: int = 2048
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    mlp: int = 6144
    vocab: int = 151936
    eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, ...] = (24, 20, 20)
    image_token_id: int = 151655


@dataclass(frozen=True)
class HeadArch:
    dim: int = 1536  # input_embedding_dim = DiT inner dim = 32 heads x 48
    heads: int = 32
    head_dim: int = 48
    layers: int = 32
    ff: int = 6144
    cross_dim: int = 2048
    out_dim: int = 1024  # DiT output_dim = hidden_size
    hidden: int = 1024
    horizon: int = 50
    action_dim: int = 132
    state_dim: int = 132
    num_embodiments: int = 32
    steps: int = 4
    buckets: int = 1000
    attend_text_every_n_blocks: int = 2
    max_seq_len: int = 1024
    vlln_eps: float = 1e-5
    norm_eps: float = 1e-5
    out_norm_eps: float = 1e-6

    def timesteps(self) -> tuple[int, ...]:
        """Discretised flow time of each Euler step: int(k / steps * buckets)."""
        return tuple(int(k / float(self.steps) * self.buckets) for k in range(self.steps))

    def cross_attends_text(self, block: int) -> bool:
        """Even blocks cross-attend to the VL tokens: text tokens every 2*n-th block, image tokens otherwise."""
        return block % (2 * self.attend_text_every_n_blocks) == 0


@dataclass(frozen=True)
class Arch:
    vision: VisionArch = field(default_factory=VisionArch)
    text: TextArch = field(default_factory=TextArch)
    head: HeadArch = field(default_factory=HeadArch)

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, qwen: Path | None = None) -> "Arch":
        """Read the sizes from config.json files and fail on any that disagree with the defaults above."""
        arch = cls()
        cfg = json.loads((Path(checkpoint) / "config.json").read_text())
        dit = cfg["diffusion_model_cfg"]
        want = {"action_horizon": arch.head.horizon, "max_action_dim": arch.head.action_dim,
                "max_state_dim": arch.head.state_dim, "num_inference_timesteps": arch.head.steps,
                "select_layer": arch.text.layers, "backbone_embedding_dim": arch.head.cross_dim,
                "hidden_size": arch.head.hidden, "max_num_embodiments": arch.head.num_embodiments,
                "num_timestep_buckets": arch.head.buckets, "use_alternate_vl_dit": True, "use_vlln": True,
                "add_pos_embed": True, "state_history_length": 1, "max_seq_len": arch.head.max_seq_len}
        got = {k: cfg.get(k) for k in want}
        got.update(dit_heads=dit["num_attention_heads"], dit_head_dim=dit["attention_head_dim"],
                   dit_layers=dit["num_layers"], dit_out=dit["output_dim"], dit_norm=dit["norm_type"],
                   dit_interleave=dit["interleave_self_attention"], dit_pos=dit["positional_embeddings"])
        want.update(dit_heads=arch.head.heads, dit_head_dim=arch.head.head_dim, dit_layers=arch.head.layers,
                    dit_out=arch.head.out_dim, dit_norm="ada_norm", dit_interleave=True, dit_pos=None)
        if qwen is not None:
            q = json.loads((Path(qwen) / "config.json").read_text())
            t, v = q["text_config"], q["vision_config"]
            got.update(t_dim=t["hidden_size"], t_heads=t["num_attention_heads"], t_kv=t["num_key_value_heads"],
                       t_hd=t["head_dim"], t_mlp=t["intermediate_size"], t_theta=t["rope_theta"],
                       t_mrope=tuple(t["rope_scaling"]["mrope_section"]), t_inter=t["rope_scaling"]["mrope_interleaved"],
                       v_depth=v["depth"], v_dim=v["hidden_size"], v_heads=v["num_heads"], v_mlp=v["intermediate_size"],
                       v_out=v["out_hidden_size"], v_ds=tuple(v["deepstack_visual_indexes"]),
                       image_token=q["image_token_id"])
            want.update(t_dim=arch.text.dim, t_heads=arch.text.heads, t_kv=arch.text.kv_heads, t_hd=arch.text.head_dim,
                        t_mlp=arch.text.mlp, t_theta=arch.text.rope_theta, t_mrope=arch.text.mrope_section,
                        t_inter=True, v_depth=arch.vision.depth, v_dim=arch.vision.dim, v_heads=arch.vision.heads,
                        v_mlp=arch.vision.mlp, v_out=arch.vision.out_dim, v_ds=arch.vision.deepstack,
                        image_token=arch.text.image_token_id)
        bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
        if bad:
            raise ValueError(f"checkpoint config differs from the ported architecture: {bad}")
        return arch


GR00T_H = Arch()
