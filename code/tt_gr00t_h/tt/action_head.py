"""The GR00T-H-N1.7 action head in TTNN: VL LayerNorm, the 32-block AlternateVLDiT and the 4-step Euler loop, for
one embodiment, batch 1. The math is tt_gr00t_h/reference/action_head.py; the layout choices are below.

  tokens       64 rows: the 50 action tokens first, the state token at row 50, rows 51..63 padding. The DiT has no
               positional encoding of its own (position embeddings are added to the action features before it),
               so moving the state token from row 0 to row 50 changes no output, and the velocity is rows 0..49.
  heads        32 heads of 48 are padded to 64 with zero weight columns (q, k, v) and zero rows (out proj), so
               q.k and the attention output are unchanged and SDPA sees a tile-aligned head dim.
  AdaLN        every (scale, shift) is a function of the step index alone, so the 4 x 33 modulations are computed
               once on the host in fp32 and uploaded as LayerNorm gamma = 1 + scale and beta = shift.
  cross K/V    the VL tokens do not change across steps: each cross-attention block's K and V are computed once per
               observation and reused by the 4 steps.
  actions      the Euler state x stays fp32 on the device; only the matmul inputs are bf16.
"""

from __future__ import annotations


import torch
import torch.nn.functional as F

import ttnn

from tt_gr00t_h.arch import GR00T_H, HeadArch
from tt_gr00t_h.reference import action_head as ref
from tt_gr00t_h.tt.profiles import Profile, kernel_config

ROWS = 64  # 50 actions + 1 state token, tile padded
TILE = 32
HP = 64  # padded head dim
NEG = -1e9


def pad_heads_out(w: torch.Tensor, b: torch.Tensor, heads: int, hd: int) -> tuple[torch.Tensor, torch.Tensor]:
    """torch Linear (heads*hd, in) -> (in, heads*HP) ttnn layout, zero columns after each head's hd."""
    i = w.shape[1]
    wp = torch.zeros(heads, HP, i)
    wp[:, :hd] = w.reshape(heads, hd, i)
    bp = torch.zeros(heads, HP)
    bp[:, :hd] = b.reshape(heads, hd)
    return wp.reshape(heads * HP, i).T.contiguous(), bp.reshape(-1)


def pad_heads_in(w: torch.Tensor, heads: int, hd: int) -> torch.Tensor:
    """torch Linear (out, heads*hd) -> (heads*HP, out) ttnn layout, zero rows after each head's hd."""
    o = w.shape[0]
    wp = torch.zeros(o, heads, HP)
    wp[:, :, :hd] = w.reshape(o, heads, hd)
    return wp.reshape(o, heads * HP).T.contiguous()


def pad_cols(t: torch.Tensor, n: int) -> torch.Tensor:
    return F.pad(t, (0, n - t.shape[-1]))


class TtActionHead:
    def __init__(self, device, w: ref.HeadWeights, profile: Profile, arch: HeadArch = GR00T_H.head):
        self.device, self.arch, self.profile, self.w = device, arch, profile, w
        a = arch
        self.mm = kernel_config(profile.matmul)
        self.ln = kernel_config(profile.layernorm)
        self.sdpa_k = kernel_config(profile.sdpa)
        self.adp = 160  # action dim 132, tile padded

        def up(t, dtype=ttnn.bfloat16):
            t = t.float()
            return ttnn.from_torch(t if t.dim() > 1 else t[None], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        wd = profile.weight_dtype
        self.vlln = (up(w["vlln.weight"]), up(w["vlln.bias"]))
        # action encoder; the sinusoid half of W2 becomes a per-step bias
        W1, b1 = w.cat("action_encoder.W1")
        W2, b2 = w.cat("action_encoder.W2")
        W3, b3 = w.cat("action_encoder.W3")
        self.enc_w1, self.enc_b1 = up(F.pad(W1, (0, 0, 0, self.adp - W1.shape[0])), wd("enc")), up(b1)
        self.enc_w2 = up(W2[: a.dim], wd("enc"))
        self.enc_c = [up(ref.sinusoid(torch.tensor([float(t)]), a.dim) @ W2[a.dim:] + b2) for t in a.timesteps()]
        self.enc_w3 = up(W3, wd("enc"))
        self.b3, self.pos = b3, w["position_embedding.weight"][: a.horizon]
        self.rowmask = up(torch.cat([torch.ones(a.horizon, a.dim), torch.zeros(ROWS - a.horizon, a.dim)]))
        dt = 1.0 / a.steps
        self.dtmask = up(torch.cat([torch.full((a.horizon, self.adp), dt), torch.zeros(ROWS - a.horizon, self.adp)]),
                         ttnn.float32)
        # blocks
        self.blocks = []
        for i in range(a.layers):
            pre = f"model.transformer_blocks.{i}."
            q = pad_heads_out(w[pre + "attn1.to_q.weight"], w[pre + "attn1.to_q.bias"], a.heads, a.head_dim)
            k = pad_heads_out(w[pre + "attn1.to_k.weight"], w[pre + "attn1.to_k.bias"], a.heads, a.head_dim)
            v = pad_heads_out(w[pre + "attn1.to_v.weight"], w[pre + "attn1.to_v.bias"], a.heads, a.head_dim)
            blk = {"o_w": up(pad_heads_in(w[pre + "attn1.to_out.0.weight"], a.heads, a.head_dim), wd("o")),
                   "o_b": up(w[pre + "attn1.to_out.0.bias"]),
                   "ff1_w": up(w[pre + "ff.net.0.proj.weight"].T, wd("ff1")), "ff1_b": up(w[pre + "ff.net.0.proj.bias"]),
                   "ff2_w": up(w[pre + "ff.net.2.weight"].T, wd("ff2")), "ff2_b": up(w[pre + "ff.net.2.bias"])}
            if i % 2 == 1:
                blk["qkv_w"] = up(torch.cat([q[0], k[0], v[0]], dim=1), wd("qkv"))
                blk["qkv_b"] = up(torch.cat([q[1], k[1], v[1]]))
            else:
                blk["q_w"], blk["q_b"] = up(q[0], wd("qkv")), up(q[1])
                blk["kv_w"] = up(torch.cat([k[0], v[0]], dim=1), wd("kv"))
                blk["kv_b"] = up(torch.cat([k[1], v[1]]))
            self.blocks.append(blk)
        # AdaLN tables: gamma = 1 + scale, beta = shift, per step
        self.ada = []
        for t in a.timesteps():
            blocks, (shift, scale) = ref.ada_params(w, t)
            self.ada.append({"blocks": [(up(1 + blocks[i, 0]), up(blocks[i, 1])) for i in range(a.layers)],
                             "out": (up(1 + scale), up(shift))})
        self.out_w, self.out_b = up(w["model.proj_out_2.weight"].T, wd("out")), up(w["model.proj_out_2.bias"])
        D1, d1 = w.cat("action_decoder.layer1")
        D2, d2 = w.cat("action_decoder.layer2")
        self.dec1_w, self.dec1_b = up(D1, wd("dec")), up(d1)
        self.dec2_w, self.dec2_b = up(pad_cols(D2, self.adp), wd("dec")), up(pad_cols(d2, self.adp))
        grid = device.compute_with_storage_grid_size()
        self.sdpa_self = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=ROWS,
                                                k_chunk_size=ROWS, exp_approx_mode=False)
        self.scale = a.head_dim ** -0.5
        self.self_mask = up(torch.cat([torch.zeros(ROWS, a.horizon + 1),
                                       torch.full((ROWS, ROWS - a.horizon - 1), NEG)], dim=1)[None, None])

    # ---------------------------------------------------------------- per prompt layout / observation
    def masks(self, image_mask: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        """Additive key masks of the cross-attention blocks for one prompt layout: text rows, image rows."""
        am = attention_mask.bool().reshape(-1)
        im = image_mask.bool().reshape(-1)
        text = torch.where(((~im) & am)[None].expand(ROWS, -1), 0.0, NEG)[None, None]
        image = torch.where((im & am)[None].expand(ROWS, -1), 0.0, NEG)[None, None]
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)  # noqa: E731
        grid = self.device.compute_with_storage_grid_size()
        return {"text_mask": up(text), "image_mask": up(image),
                "sdpa_cross": ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=ROWS,
                                                     k_chunk_size=TILE, exp_approx_mode=False)}

    def token_table(self, state: torch.Tensor) -> torch.Tensor:
        """(1, 64, 1536) host table added to the masked action features: action bias + position embedding on rows
        0..49, the state token on row 50, zero padding."""
        a = self.arch
        table = torch.zeros(1, ROWS, a.dim)
        table[0, : a.horizon] = self.b3 + self.pos
        table[0, a.horizon] = ref.state_features(self.w, state.float()).reshape(a.dim)
        return table

    def upload_table(self, table: torch.Tensor, host_only: bool = False):
        if host_only:
            return ttnn.from_torch(table, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        return ttnn.from_torch(table, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

    def prepare(self, backbone, masks: dict, table) -> dict:
        """backbone: device (1, S, 2048) hidden states (S tile aligned). Device ops only: VL LayerNorm and every
        cross block's K and V heads. Returns the per-observation context."""
        a = self.arch
        s = backbone.shape[-2]
        vl = ttnn.layer_norm(backbone, weight=self.vlln[0], bias=self.vlln[1], epsilon=a.vlln_eps,
                             compute_kernel_config=self.ln)
        kv = {}
        for i in range(0, a.layers, 2):
            blk = self.blocks[i]
            t = ttnn.linear(vl, blk["kv_w"], bias=blk["kv_b"], compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
            k = ttnn.slice(t, [0, 0, 0], [1, s, a.heads * HP])
            v = ttnn.slice(t, [0, 0, a.heads * HP], [1, s, 2 * a.heads * HP])
            ttnn.deallocate(t)
            kv[i] = (self._heads(k), self._heads(v))
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        return {"vl": vl, "kv": kv, "table": table, **masks}

    def _heads(self, t):
        """(1, S, 32*64) -> (1, 32, S, 64)."""
        s = t.shape[-2]
        t = ttnn.reshape(t, [1, s, self.arch.heads, HP])
        return ttnn.permute(t, (0, 2, 1, 3))

    # ---------------------------------------------------------------- per step
    def encode_actions(self, x, step: int, ctx: dict):
        """x: device fp32 (1, 64, 160) actions -> (1, 64, 1536) state + action tokens."""
        xb = ttnn.typecast(x, ttnn.bfloat16)
        h = ttnn.linear(xb, self.enc_w1, bias=self.enc_b1, compute_kernel_config=self.mm)
        ttnn.deallocate(xb)
        g = ttnn.linear(h, self.enc_w2, bias=self.enc_c[step], compute_kernel_config=self.mm)
        ttnn.deallocate(h)
        h = ttnn.silu(g)
        ttnn.deallocate(g)
        g = ttnn.linear(h, self.enc_w3, compute_kernel_config=self.mm)
        ttnn.deallocate(h)
        m = ttnn.multiply(g, self.rowmask)
        ttnn.deallocate(g)
        out = ttnn.add(m, ctx["table"])
        ttnn.deallocate(m)
        return out

    def attention(self, i: int, h, ctx: dict):
        a, blk = self.arch, self.blocks[i]
        if i % 2 == 1:
            qkv = ttnn.linear(h, blk["qkv_w"], bias=blk["qkv_b"], compute_kernel_config=self.mm)
            q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=a.heads,
                                                                            transpose_key=False)
            ttnn.deallocate(qkv)
            o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, attn_mask=self.self_mask,
                                                              scale=self.scale, program_config=self.sdpa_self,
                                                              compute_kernel_config=self.sdpa_k)
            for t in (q, k, v):
                ttnn.deallocate(t)
        else:
            qf = ttnn.linear(h, blk["q_w"], bias=blk["q_b"], compute_kernel_config=self.mm)
            q = self._heads(qf)
            ttnn.deallocate(qf)
            k, v = ctx["kv"][i]
            mask = ctx["text_mask"] if a.cross_attends_text(i) else ctx["image_mask"]
            o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, attn_mask=mask,
                                                              scale=self.scale, program_config=ctx["sdpa_cross"],
                                                              compute_kernel_config=self.sdpa_k)
            ttnn.deallocate(q)
        c = ttnn.transformer.concatenate_heads(o)
        ttnn.deallocate(o)
        out = ttnn.linear(c, blk["o_w"], bias=blk["o_b"], compute_kernel_config=self.mm)
        ttnn.deallocate(c)
        return out

    def block(self, i: int, x, step: int, ctx: dict):
        a, blk = self.arch, self.blocks[i]
        g, b = self.ada[step]["blocks"][i]
        h = ttnn.layer_norm(x, weight=g, bias=b, epsilon=a.norm_eps, compute_kernel_config=self.ln)
        att = self.attention(i, h, ctx)
        ttnn.deallocate(h)
        x2 = ttnn.add(x, att)
        ttnn.deallocate(att)
        h = ttnn.layer_norm(x2, epsilon=a.norm_eps, compute_kernel_config=self.ln)
        f = ttnn.linear(h, blk["ff1_w"], bias=blk["ff1_b"], compute_kernel_config=self.mm)
        ttnn.deallocate(h)
        h = ttnn.gelu(f, fast_and_approximate_mode=False)
        ttnn.deallocate(f)
        f = ttnn.linear(h, blk["ff2_w"], bias=blk["ff2_b"], compute_kernel_config=self.mm)
        ttnn.deallocate(h)
        out = ttnn.add(x2, f)
        ttnn.deallocate(x2)
        ttnn.deallocate(f)
        return out

    def velocity(self, sa, step: int, ctx: dict, capture: dict | None = None):
        """(1, 64, 1536) tokens -> (1, 64, 160) decoder output (rows 0..49 are the velocity). sa is consumed."""
        a = self.arch
        x = sa
        for i in range(a.layers):
            y = self.block(i, x, step, ctx)
            ttnn.deallocate(x)
            x = y
            if capture is not None:
                capture[f"block{i:02d}"] = to_host(x)
        g, b = self.ada[step]["out"]
        h = ttnn.layer_norm(x, weight=g, bias=b, epsilon=a.out_norm_eps, compute_kernel_config=self.ln)
        ttnn.deallocate(x)
        o = ttnn.linear(h, self.out_w, bias=self.out_b, compute_kernel_config=self.mm)
        ttnn.deallocate(h)
        if capture is not None:
            capture["out"] = to_host(o)
        h = ttnn.linear(o, self.dec1_w, bias=self.dec1_b, compute_kernel_config=self.mm, activation="relu")
        ttnn.deallocate(o)
        v = ttnn.linear(h, self.dec2_w, bias=self.dec2_b, compute_kernel_config=self.mm)
        ttnn.deallocate(h)
        return v

    def sample(self, x, ctx: dict, stages: dict | None = None):
        """x: device fp32 (1, 64, 160) noise (rows >= 50 zero, kept) -> new fp32 actions, same layout."""
        x0 = x
        for s in range(self.arch.steps):
            sa = self.encode_actions(x, s, ctx)
            if stages is not None:
                stages[f"step{s}.sa_embs"] = to_host(sa)
            cap = {} if stages is not None else None
            v = self.velocity(sa, s, ctx, cap)
            dv = ttnn.multiply(v, self.dtmask, dtype=ttnn.float32)
            ttnn.deallocate(v)
            x2 = ttnn.add(x, dv, dtype=ttnn.float32)
            ttnn.deallocate(dv)
            if x is not x0:
                ttnn.deallocate(x)
            x = x2
            if stages is not None:
                for k, t in cap.items():
                    stages[f"step{s}.{k}"] = t
                stages[f"step{s}.actions"] = to_host(x)
        return x

    def upload_noise(self, noise: torch.Tensor, host_only: bool = False):
        """(1, 50, 132) -> fp32 (1, 64, 160), on the device unless host_only."""
        a = self.arch
        x = torch.zeros(1, ROWS, self.adp)
        x[0, : a.horizon, : a.action_dim] = noise[0].float()
        if host_only:
            return ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        return ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)

    @staticmethod
    def read_actions(x, arch: HeadArch = GR00T_H.head) -> torch.Tensor:
        return ttnn.to_torch(x).float().reshape(1, ROWS, -1)[:, : arch.horizon, : arch.action_dim]

    def release(self, ctx: dict):
        """Free what prepare() allocated (not the masks or the table, which the caller owns)."""
        for k, v in ctx["kv"].values():
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        ttnn.deallocate(ctx["vl"])


def to_host(t) -> torch.Tensor:
    return ttnn.to_torch(t).float()
