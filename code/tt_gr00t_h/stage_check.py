"""Per-stage PCC / NRMSE of the TTNN port against the upstream fp32 goldens (used by code/scripts/stage_device.py and
tests/test_pcc_device.py).

Modes:
  isolated  each stage from the golden input of that stage: vision tower from pixel_values, text decoder from the
            golden vision outputs, action head from the golden backbone features, with the golden noise.
  chained   the whole device pipeline from pixel_values and token ids to the action chunk.
Device rows are put back in upstream order (state token first) before comparing DiT tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tt_gr00t_h.arch import GR00T_H
from tt_gr00t_h.host.processor import ModelInputs
from tt_gr00t_h.host.state_action import Embodiment
from tt_gr00t_h.metrics import action_errors, compare


def upstream_rows(t: torch.Tensor) -> torch.Tensor:
    t = t.reshape(64, -1)
    return torch.cat([t[50:51], t[:50]])[None]


def run(policy, embodiment: Embodiment, files: list[Path], mode: str, verbose: bool = False) -> dict:
    """policy: a tt.pipeline.TtPolicy. Needs ttnn and an open device."""
    import ttnn

    from tt_gr00t_h.tt.action_head import TtActionHead, to_host

    mesh, bb, head = policy.mesh, policy.backbone, policy.head
    up = lambda t: ttnn.from_torch(t.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
    out = {}
    for f in files:
        g = torch.load(f)
        r = {}
        inputs = ModelInputs(input_ids=g["input.input_ids"], attention_mask=g["input.attention_mask"],
                             pixel_values=g["input.pixel_values"], image_grid_thw=g["input.image_grid_thw"],
                             state=g["input.state"], embodiment_id=embodiment.projector)
        lay = policy._layout(inputs)
        patches, ids = bb.upload_inputs(inputs.input_ids, inputs.pixel_values)
        if mode == "isolated":
            tokens, deep = bb.run_vision(patches, lay.backbone)
            r["vision.embeds"] = compare(to_host(tokens), g["vision.embeds"])
            for j, x in enumerate(deep):
                r[f"vision.deepstack{j}"] = compare(to_host(x), g[f"vision.deepstack{j}"])
            for x in (tokens, *deep):
                ttnn.deallocate(x)
            gt = up(g["vision.embeds"])
            hs = bb.run_text(ids, gt, [up(g[f"vision.deepstack{j}"]) for j in range(3)], lay.backbone)
            ttnn.deallocate(gt)
            r["backbone"] = compare(to_host(hs), g["llm.layer15"])
            ttnn.deallocate(hs)
            backbone = up(g["llm.layer15"])
        else:
            backbone = bb.forward(patches, ids, lay.backbone)
            r["backbone"] = compare(to_host(backbone), g["llm.layer15"])
        table = head.upload_table(head.token_table(inputs.state))
        ctx = head.prepare(backbone, lay.masks, table)
        r["vlln"] = compare(to_host(ctx["vl"]), g["action_head.vlln"])
        stages = {} if mode == "isolated" else None
        x0 = head.upload_noise(g["noise"])
        x = head.sample(x0, ctx, stages)
        act = TtActionHead.read_actions(x)
        head.release(ctx)
        for t in (x, x0, table, backbone, patches, ids):
            ttnn.deallocate(t)
        if stages is not None:
            for s in range(GR00T_H.head.steps):
                r[f"step{s}.sa_embs"] = compare(upstream_rows(stages[f"step{s}.sa_embs"]), g[f"dit.step{s}.sa_embs"])
                r[f"step{s}.out"] = compare(upstream_rows(stages[f"step{s}.out"]), g[f"dit.step{s}.out"])
            for i in range(GR00T_H.head.layers):
                r[f"step0.block{i:02d}"] = compare(upstream_rows(stages[f"step0.block{i:02d}"]),
                                                   g[f"dit.step0.block{i:02d}"])
        width = embodiment.action_width
        r["actions"] = compare(act, g["action.normalized"])
        r["actions_used"] = compare(act[..., :width], g["action.normalized"][..., :width])
        raw = {k[len("input.raw_state."):]: v[0, 0].numpy() for k, v in g.items() if k.startswith("input.raw_state.")}
        dec = embodiment.decode(act[0].numpy(), raw)
        r["decoded"] = action_errors(dec, {k: g[f"action.decoded.{k}"][0].numpy() for k in dec})
        out[f.stem] = r
        if verbose:
            print(f.stem, json.dumps({k: (round(v["pcc"], 6), round(v["nrmse"], 5)) for k, v in r.items()
                                      if "pcc" in v and (not k.startswith("step0.block") or k.endswith(("00", "15", "31")))}),
                  json.dumps(r["decoded"]), flush=True)
    return out


GROUPS = {  # gated stage group -> the per-observation keys it covers
    "vision.embeds": lambda k: k == "vision.embeds",
    "vision.deepstack": lambda k: k.startswith("vision.deepstack"),
    "backbone": lambda k: k == "backbone",
    "vlln": lambda k: k == "vlln",
    "dit.sa_embs": lambda k: k.endswith(".sa_embs"),
    "dit.block": lambda k: k.startswith("step0.block"),
    "dit.out": lambda k: k.startswith("step") and k.endswith(".out"),
    "actions_used": lambda k: k == "actions_used",
}


def worst(per_obs: dict) -> dict:
    """{group: {pcc: min, nrmse: max}} over the observations and the stages of each group."""
    res = {}
    for group, match in GROUPS.items():
        vals = [v for o in per_obs.values() for k, v in o.items() if match(k) and "pcc" in v]
        if vals:
            res[group] = {"pcc": min(v["pcc"] for v in vals), "nrmse": max(v["nrmse"] for v in vals)}
    return res


