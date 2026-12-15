"""fp32 torch reference of the GR00T-H-N1.7 action head: VL LayerNorm, embodiment-specific state and action MLPs, the
32-block AlternateVLDiT (AdaLN, cross-attention that alternates between text and image tokens, interleaved
self-attention) and 4 Euler steps of flow matching.

Written from NVIDIA's GR00T-H code (gr00t/model/gr00t_n1d7/gr00t_n1d7.py, gr00t/model/modules/dit.py,
embodiment_conditioned_mlp.py; Apache-2.0) and the diffusers modules it builds on (Timesteps, TimestepEmbedding,
Attention, FeedForward), with no dependency on either package. Dropout is the identity at inference and is left out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tt_gr00t_h.arch import GR00T_H, HeadArch


def sinusoid(t: torch.Tensor, dim: int) -> torch.Tensor:
    """MultiEmbodimentActionEncoder's encoding of the (B,) step index: [sin, cos] over dim/2 log-spaced frequencies."""
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, dtype=torch.float32) * (math.log(10000.0) / half))
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def timestep_proj(t: torch.Tensor, channels: int = 256) -> torch.Tensor:
    """diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1): [cos, sin]."""
    half = channels // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / (half - 1)
    ang = t.float()[:, None] * torch.exp(exponent)[None]
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


def cat_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x @ w + b


@dataclass
class HeadWeights:
    """fp32 weights of one embodiment, as (in, out) matrices."""

    sd: dict[str, torch.Tensor]
    embodiment: int
    arch: HeadArch = GR00T_H.head

    def __getitem__(self, k: str) -> torch.Tensor:
        return self.sd[k]

    def cat(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sd[f"{name}.W"][self.embodiment], self.sd[f"{name}.b"][self.embodiment]

    def lin(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sd[f"{name}.weight"].T, self.sd[f"{name}.bias"]

    @property
    def state_dropped(self) -> bool:
        """Embodiments trained with state dropout probability 1 see a zero state at inference."""
        return bool(self.sd["dropout_prob_by_embodiment"][self.embodiment] > 0.999)


def vl_norm(w: HeadWeights, vl: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(vl, (vl.shape[-1],), w["vlln.weight"], w["vlln.bias"], w.arch.vlln_eps)


def state_features(w: HeadWeights, state: torch.Tensor) -> torch.Tensor:
    """(B, 1, 132) normalised state -> (B, 1, 1536)."""
    if w.state_dropped:
        state = torch.zeros_like(state)
    h = F.relu(cat_linear(state, *w.cat("state_encoder.layer1")))
    return cat_linear(h, *w.cat("state_encoder.layer2"))


def action_features(w: HeadWeights, actions: torch.Tensor, t: int) -> torch.Tensor:
    """(B, 50, 132) noisy actions at bucket t -> (B, 50, 1536), position embedding added."""
    b, n, _ = actions.shape
    a = cat_linear(actions, *w.cat("action_encoder.W1"))
    tau = sinusoid(torch.full((b * n,), float(t)), w.arch.dim).reshape(b, n, -1)
    x = cat_linear(torch.cat([a, tau], dim=-1), *w.cat("action_encoder.W2"))
    x = cat_linear(x * torch.sigmoid(x), *w.cat("action_encoder.W3"))
    return x + w["position_embedding.weight"][:n][None]


def temb(w: HeadWeights, t: int) -> torch.Tensor:
    """(1, 1536) DiT timestep embedding."""
    p = timestep_proj(torch.tensor([float(t)]))
    h = F.linear(p, w["model.timestep_encoder.timestep_embedder.linear_1.weight"],
                 w["model.timestep_encoder.timestep_embedder.linear_1.bias"])
    return F.linear(F.silu(h), w["model.timestep_encoder.timestep_embedder.linear_2.weight"],
                    w["model.timestep_encoder.timestep_embedder.linear_2.bias"])


def ada_params(w: HeadWeights, t: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every AdaLN modulation for flow step bucket t, a pure function of t: (32, 2, 1536) block (scale, shift) and
    (2, 1536) output (shift, scale). The device graph uploads these per step instead of running the timestep MLPs."""
    e = F.silu(temb(w, t))
    blocks = []
    for i in range(w.arch.layers):
        m = F.linear(e, w[f"model.transformer_blocks.{i}.norm1.linear.weight"],
                     w[f"model.transformer_blocks.{i}.norm1.linear.bias"])
        blocks.append(torch.stack(m.chunk(2, dim=1), dim=0)[:, 0])  # (scale, shift)
    out = F.linear(e, w["model.proj_out_1.weight"], w["model.proj_out_1.bias"])
    return torch.stack(blocks), torch.stack(out.chunk(2, dim=1), dim=0)[:, 0]  # out: (shift, scale)


def attention(w: HeadWeights, i: int, x: torch.Tensor, ctx: torch.Tensor | None, mask: torch.Tensor | None):
    a = w.arch
    pre = f"model.transformer_blocks.{i}.attn1."
    src = x if ctx is None else ctx
    q = F.linear(x, w[pre + "to_q.weight"], w[pre + "to_q.bias"])
    k = F.linear(src, w[pre + "to_k.weight"], w[pre + "to_k.bias"])
    v = F.linear(src, w[pre + "to_v.weight"], w[pre + "to_v.bias"])
    b = x.shape[0]
    q, k, v = (t.reshape(b, -1, a.heads, a.head_dim).transpose(1, 2) for t in (q, k, v))
    m = None if mask is None else mask[:, None, None, :]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    o = o.transpose(1, 2).reshape(b, -1, a.dim)
    return F.linear(o, w[pre + "to_out.0.weight"], w[pre + "to_out.0.bias"])


def block(w: HeadWeights, i: int, x, vl, scale, shift, text_mask, image_mask):
    a = w.arch
    h = F.layer_norm(x, (a.dim,), eps=a.norm_eps) * (1 + scale) + shift
    if i % 2 == 1:
        x = x + attention(w, i, h, None, None)
    else:
        x = x + attention(w, i, h, vl, text_mask if a.cross_attends_text(i) else image_mask)
    h = F.layer_norm(x, (a.dim,), eps=a.norm_eps)
    pre = f"model.transformer_blocks.{i}.ff.net."
    h = F.gelu(F.linear(h, w[pre + "0.proj.weight"], w[pre + "0.proj.bias"]), approximate="tanh")
    return x + F.linear(h, w[pre + "2.weight"], w[pre + "2.bias"])


def dit(w: HeadWeights, sa: torch.Tensor, vl: torch.Tensor, t: int, text_mask, image_mask, capture=None):
    """(B, 51, 1536) state+action tokens -> (B, 51, 1024)."""
    a = w.arch
    blocks, (shift, scale) = ada_params(w, t)
    x = sa
    for i in range(a.layers):
        x = block(w, i, x, vl, blocks[i, 0], blocks[i, 1], text_mask, image_mask)
        if capture is not None:
            capture[f"block{i:02d}"] = x
    x = F.layer_norm(x, (a.dim,), eps=a.out_norm_eps) * (1 + scale) + shift
    return F.linear(x, w["model.proj_out_2.weight"], w["model.proj_out_2.bias"])


def decode(w: HeadWeights, y: torch.Tensor) -> torch.Tensor:
    h = F.relu(cat_linear(y, *w.cat("action_decoder.layer1")))
    return cat_linear(h, *w.cat("action_decoder.layer2"))


@torch.no_grad()
def sample(w: HeadWeights, backbone: torch.Tensor, image_mask: torch.Tensor, attention_mask: torch.Tensor,
           state: torch.Tensor, noise: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
    """Flow-matching Euler integration from `noise` (B, 50, 132): the normalised action chunk (B, 50, 132).

    backbone: (B, S, 2048) VLM hidden states; image_mask, attention_mask: (B, S) bool."""
    a = w.arch
    vl = vl_norm(w, backbone)
    text_mask = (~image_mask) & attention_mask
    img_mask = image_mask & attention_mask
    sf = state_features(w, state)
    if stages is not None:
        stages["vlln"], stages["state_features"] = vl, sf
    x = noise
    dt = 1.0 / a.steps
    for s, t in enumerate(a.timesteps()):
        sa = torch.cat([sf, action_features(w, x, t)], dim=1)
        cap = {} if stages is not None and s == 0 else None
        out = dit(w, sa, vl, t, text_mask, img_mask, cap)
        vel = decode(w, out)[:, -a.horizon:]
        x = x + dt * vel
        if stages is not None:
            stages[f"step{s}.sa_embs"], stages[f"step{s}.out"], stages[f"step{s}.velocity"] = sa, out, vel
            stages[f"step{s}.actions"] = x
            for k, v in (cap or {}).items():
                stages[f"step{s}.{k}"] = v
    return x
