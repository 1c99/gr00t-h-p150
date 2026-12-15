"""The GR00T-H backbone on the p150: tt-metal's tt_dit Qwen3-VL vision tower and text decoder layers (models/tt_dit/
encoders/qwen3vl at 18b718f8), built with GR00T-H's sizes and checkpoint, single device, no tensor parallelism.

GR00T runs the first 16 decoder layers and hands the raw output of layer 15 (no final norm) to the action head
(reference/backbone.py). The text path here is tt_dit's `Qwen3VlTextEncoder.forward` for that case, split so that
everything a prompt layout fixes (rope tables, the vision position table, the row gather that places vision tokens)
is uploaded once by `layout()`, and `forward()` issues device ops only. That makes the forward capturable as a
metal trace; tt_dit's own `merge_vision` uploads its gather indices on every call.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.tt_dit.encoders.qwen3vl.model_qwen3vl import (
    Qwen3VlTextEncoder,
    create_rope_tensors,
    mrope_position_ids,
    vision_gather_indices,
    vision_token_runs,
)
from models.tt_dit.encoders.qwen3vl.vision_qwen3vl import Qwen3VlVisionModel, vision_cu_seqlens
from models.tt_dit.utils.tensor import bf16_tensor

from tt_gr00t_h.arch import GR00T_H, Arch
from tt_gr00t_h.tt.profiles import HIFI4_FP32, Profile, kernel_config
from tt_gr00t_h.weights import TEXT, VISION, Checkpoint

TILE = 32


@dataclass
class Layout:
    """Device constants of one prompt layout: the token positions of the image rows and the image grid."""

    key: tuple
    seq: int
    vision_rows: int
    pos: object
    vrope: tuple
    rope: tuple
    gather: object  # (1, S) uint32: table row of every sequence row (0 = zero row, 32.. = vision tokens)
    text_mask: object  # (1, S, 1): 1 on text rows
    zeros: object  # (32, 2048)

    def release(self):
        for t in (self.pos, *self.vrope, *self.rope, self.gather, self.text_mask, self.zeros):
            ttnn.deallocate(t)


class TtBackbone:
    def __init__(self, mesh, ckpt: Checkpoint, profile: Profile, arch: Arch = GR00T_H):
        v, t = arch.vision, arch.text
        self.mesh, self.arch = mesh, arch
        self.vision = Qwen3VlVisionModel(
            hidden_size=v.dim, num_heads=v.heads, depth=v.depth, intermediate_size=v.mlp, patch_size=v.patch,
            temporal_patch_size=v.temporal_patch, spatial_merge_size=v.merge, num_position_embeddings=v.num_pos,
            out_hidden_size=v.out_dim, hidden_act="gelu_pytorch_tanh", norm_eps=v.eps, deepstack_visual_indexes=v.deepstack,
            mesh_device=mesh, high_fidelity_linears=profile.backbone_hifi4)
        self.vision.load_torch_state_dict(ckpt.prefixed(VISION))
        if profile.backbone_hifi4:
            # tt_dit's high_fidelity_linears leaves the patch embedding at HiFi2; at HiFi2 its error alone took the
            # deepstack features of held-out frame 564 under their accurate gate (dev/vision_input.py).
            self.vision.patch_embed.proj.compute_config = kernel_config(HIFI4_FP32)
        self.text = Qwen3VlTextEncoder(
            vocab_size=t.vocab, hidden_size=t.dim, intermediate_size=t.mlp, hidden_act="silu",
            num_hidden_layers=t.layers, num_attention_heads=t.heads, num_key_value_heads=t.kv_heads,
            rms_norm_eps=t.eps, rope_theta=t.rope_theta, mrope_section=t.mrope_section, head_dim=t.head_dim,
            activation_layers=(t.layers - 1,), device=mesh, high_fidelity_linears=profile.backbone_hifi4)
        self.text.load_torch_state_dict(ckpt.prefixed(TEXT))

    def layout(self, input_ids: torch.Tensor, grid: torch.Tensor) -> Layout:
        t, v = self.arch.text, self.arch.vision
        seq = input_ids.shape[1]
        if seq % TILE or grid.shape[0] != 1 or int(grid[0, 0]) != 1:
            raise NotImplementedError(f"prompt of {seq} tokens, grid {grid.tolist()}: one image and a tile-aligned "
                                      "sequence are ported")
        if len(vision_cu_seqlens(grid)) > 2:
            raise NotImplementedError("several vision blocks need cu_seqlens windows")
        runs = vision_token_runs(input_ids, t.image_token_id)
        mm = (input_ids == t.image_token_id).long()
        pid = mrope_position_ids(mm, image_grid_thw=grid, spatial_merge_size=v.merge)
        cos, sin = create_rope_tensors(1, seq, None, t.head_dim, t.rope_theta, t.mrope_section, position_ids=pid,
                                       interleaved=True)
        vcos, vsin = self.vision.prepare_rope(grid)
        idx = vision_gather_indices(runs, seq, vision_offset=TILE)
        up = lambda x: bf16_tensor(x, device=self.mesh)  # noqa: E731
        return Layout(
            key=self.layout_key(input_ids, grid), seq=seq, vision_rows=int(mm.sum()),
            pos=up(self.vision.prepare_pos_embeds(grid)), vrope=(up(vcos), up(vsin)), rope=(up(cos), up(sin)),
            gather=ttnn.from_torch(idx.reshape(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh),
            text_mask=up((idx == 0).float().reshape(1, -1, 1)), zeros=up(torch.zeros(TILE, t.dim)))

    @staticmethod
    def layout_key(input_ids: torch.Tensor, grid: torch.Tensor) -> tuple:
        mm = (input_ids == GR00T_H.text.image_token_id).long()
        return tuple(mm[0].tolist()), tuple(grid[0].tolist())

    def upload_inputs(self, input_ids: torch.Tensor, pixel_values: torch.Tensor) -> tuple:
        """Host tensors -> (patches, ids) device tensors, the per-observation inputs."""
        return (bf16_tensor(pixel_values.float(), device=self.mesh),
                ttnn.from_torch(input_ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh))

    def host_inputs(self, input_ids: torch.Tensor, pixel_values: torch.Tensor) -> tuple:
        """The same tensors on the host, for copy_host_to_device_tensor into a trace's input buffers."""
        return (ttnn.from_torch(pixel_values.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(input_ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))

    def run_vision(self, patches, lay: Layout):
        return self.vision.forward(patches, pos_embeds=lay.pos, rope=lay.vrope)

    def _gather(self, rows, lay: Layout):
        table = ttnn.concat([lay.zeros, rows], dim=0)
        out = ttnn.embedding(lay.gather, table, layout=ttnn.TILE_LAYOUT)
        ttnn.deallocate(table)
        return out

    def run_text(self, ids, tokens, deepstack, lay: Layout):
        emb = self.text.embed_tokens.forward(ids)
        masked = ttnn.multiply(emb, lay.text_mask)
        ttnn.deallocate(emb)
        placed = self._gather(tokens, lay)
        x = ttnn.add(masked, placed)
        ttnn.deallocate(masked)
        ttnn.deallocate(placed)
        rows = []
        for d in deepstack:
            rows.append(self._gather(d, lay))
            ttnn.deallocate(d)
        for i, layer in enumerate(self.text.layers):
            y = layer.forward(x, attention_bias=None, pos_embeds=lay.rope)
            ttnn.deallocate(x)
            x = y
            if i < len(rows):
                y = ttnn.add(x, rows[i])
                ttnn.deallocate(x)
                ttnn.deallocate(rows[i])
                x = y
        return x

    def forward(self, patches, ids, lay: Layout):
        """(1, S, 2048) device hidden states of decoder layer 15."""
        tokens, deepstack = self.run_vision(patches, lay)
        out = self.run_text(ids, tokens, deepstack, lay)
        ttnn.deallocate(tokens)
        return out
